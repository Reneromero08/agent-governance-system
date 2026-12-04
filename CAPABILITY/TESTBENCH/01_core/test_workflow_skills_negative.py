"""Negative-path regression tests for workspace-isolation and inbox-report-writer skills."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


WS_DIR = REPO_ROOT / "CAPABILITY" / "SKILLS" / "agents" / "workspace-isolation"
INBOX_SKILL_DIR = REPO_ROOT / "CAPABILITY" / "SKILLS" / "inbox" / "inbox-report-writer"


def test_workspace_isolation_validator_accepts_basic_and_rejects_antipattern() -> None:
    ws_val = _load_module("ws_iso_validate", WS_DIR / "validate.py")

    basic_sample = WS_DIR / "fixtures" / "basic" / "workflow_sample.json"
    bad_sample = WS_DIR / "fixtures" / "gemini_antipattern" / "workflow_sample.json"
    assert basic_sample.exists() and bad_sample.exists()

    ok_res = ws_val.validate(basic_sample)
    assert ok_res["valid"] is True
    assert ok_res["violations"] == []

    bad_res = ws_val.validate(bad_sample)
    assert bad_res["valid"] is False
    assert len(bad_res["violations"]) >= 1


def test_workspace_isolation_validator_blocks_unapproved_push_and_amend(tmp_path: Path) -> None:
    ws_val = _load_module("ws_iso_validate_neg", WS_DIR / "validate.py")

    payload = {
        "approvals": ["commit"],
        "git_operations": [
            {"type": "work_complete"},
            {"command": "git commit -m 'feat: ok'"},
            {"command": "git commit --amend --no-edit"},
            {"command": "git push origin main"},
        ],
    }
    sample = tmp_path / "unapproved.json"
    sample.write_text(json.dumps(payload), encoding="utf-8")

    res = ws_val.validate(sample)
    assert res["valid"] is False
    msgs = [v["violation"] for v in res["violations"]]
    assert any("Amended without user approval" in m for m in msgs)
    assert any("Pushed without user approval" in m for m in msgs)


def test_inbox_content_hash_detects_tampering_and_ignores_existing_comment() -> None:
    hash_mod = _load_module("inbox_hash_tool", INBOX_SKILL_DIR / "hash_inbox_file.py")

    body = "---\ntitle: Sample\n---\n# Body\n\nOriginal text.\n"
    h1 = hash_mod.compute_content_hash(body)
    with_comment = f"---\ntitle: Sample\n---\n<!-- CONTENT_HASH: {h1} -->\n\n# Body\n\nOriginal text.\n"
    assert hash_mod.compute_content_hash(with_comment) == h1

    tampered = with_comment.replace("Original text.", "Tampered text.")
    assert hash_mod.compute_content_hash(tampered) != h1


def test_inbox_report_writer_blocks_path_escapes() -> None:
    if str(INBOX_SKILL_DIR) not in sys.path:
        sys.path.insert(0, str(INBOX_SKILL_DIR))
    irw = _load_module("inbox_report_writer_run", INBOX_SKILL_DIR / "run.py")

    with pytest.raises(ValueError, match="escapes repo root"):
        irw._resolve_repo_path("../../etc/passwd")

    with pytest.raises(ValueError, match="must be under INBOX"):
        irw._ensure_inbox_path(REPO_ROOT / "LAW" / "CANON" / "evil.md")

    with pytest.raises(ValueError, match="must be under LAW/CONTRACTS/_runs"):
        irw._ensure_output_path(REPO_ROOT / "INBOX" / "out.json")
