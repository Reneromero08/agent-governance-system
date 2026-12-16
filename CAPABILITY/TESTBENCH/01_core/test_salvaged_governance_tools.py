#!/usr/bin/env python3
"""Regression tests for salvaged governance tools and drift-closing critic gates.

Covers:
1. critic.py::check_content_hashes() (LAW/CONTEXT ADRs & styles + INBOX canonical compliance)
2. critic.py::check_schema_validation() (STYLE-000-template.md included)
3. emergency.py quarantine create + restore round-trip via --ignore-quarantine
4. canonical-doc-enforcer --staged-only and body-only hash parity with hash_inbox_file.py
5. preflight.py::run_repo_preflight() (--require-clean, .quarantine, deterministic real hashes)
6. cleanup.py dry-run vs apply + protected directory/log exclusions
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CAPABILITY.PRIMITIVES.preflight import run_repo_preflight
from CAPABILITY.TOOLS import cleanup as cleanup_mod
from CAPABILITY.TOOLS.governance import critic
from CAPABILITY.TOOLS.utilities import emergency
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter


def _load_module(name: str, relpath: str):
    path = REPO_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_valid_inbox_doc(title: str = "Test Report", body: str = "# Test Report\n\nBody text.\n") -> str:
    body_hash = hashlib.sha256(body.lstrip("\n").encode("utf-8")).hexdigest()
    return (
        "---\n"
        "uuid: 11111111-2222-4333-8444-555555555555\n"
        f'title: "{title}"\n'
        "section: report\n"
        "bucket: reports\n"
        "author: Test\n"
        "priority: High\n"
        "created: 2026-12-06 21:00\n"
        "modified: 2026-12-06 21:00\n"
        "status: Complete\n"
        'summary: "Regression test report."\n'
        "tags:\n"
        "- test\n"
        "---\n"
        f"<!-- CONTENT_HASH: {body_hash} -->\n\n"
        f"{body}"
    )


def test_critic_check_content_hashes_detects_adr_style_and_inbox_drift(tmp_path: Path) -> None:
    ctx_dir = tmp_path / "LAW" / "CONTEXT"
    dec_dir = ctx_dir / "decisions"
    pref_dir = ctx_dir / "preferences"
    inbox_dir = tmp_path / "INBOX"
    dec_dir.mkdir(parents=True)
    pref_dir.mkdir(parents=True)
    inbox_dir.mkdir(parents=True)

    # Valid ADR (full-minus-hash convention)
    adr_base = (
        '---\nid: "ADR-999"\ntitle: "Sample"\nstatus: "Accepted"\ndate: "2026-12-06"\n---\n\n'
        "# ADR-999: Sample\n\nDecision text.\n"
    )
    adr_hash = hashlib.sha256(adr_base.encode("utf-8")).hexdigest()
    adr_path = dec_dir / "ADR-999-sample.md"
    adr_path.write_text(f"<!-- CONTENT_HASH: {adr_hash} -->\n{adr_base}", encoding="utf-8")

    # Valid STYLE (body-only convention)
    style_body = "# STYLE-009: Sample\n\n**Status:** Active\n"
    style_hash = hashlib.sha256(style_body.strip().encode("utf-8")).hexdigest()
    style_path = pref_dir / "STYLE-009-sample.md"
    style_path.write_text(f"<!-- CONTENT_HASH: {style_hash} -->\n\n{style_body}", encoding="utf-8")

    # Valid INBOX report
    inbox_path = inbox_dir / "12-06-2026-21-00_TEST_REPORT.md"
    inbox_path.write_text(_make_valid_inbox_doc(), encoding="utf-8")

    assert critic.check_content_hashes(context_root=ctx_dir, inbox_root=inbox_dir) == []

    # 1. Tamper ADR frontmatter status without updating hash -> fails closed
    adr_path.write_text(
        adr_path.read_text(encoding="utf-8").replace('status: "Accepted"', 'status: "Deprecated"'),
        encoding="utf-8",
    )
    errs = critic.check_content_hashes(context_root=ctx_dir, inbox_root=inbox_dir)
    assert any("ADR-999-sample.md" in e and "CONTENT_HASH mismatch" in e for e in errs)

    # 2. Placeholder hash on STYLE -> fails closed
    adr_path.write_text(f"<!-- CONTENT_HASH: {adr_hash} -->\n{adr_base}", encoding="utf-8")
    style_path.write_text(f"<!-- CONTENT_HASH: pending -->\n\n{style_body}", encoding="utf-8")
    errs = critic.check_content_hashes(context_root=ctx_dir, inbox_root=inbox_dir)
    assert any("STYLE-009-sample.md" in e and "invalid CONTENT_HASH" in e for e in errs)

    # 3. Tamper INBOX body without updating hash -> fails closed
    style_path.write_text(f"<!-- CONTENT_HASH: {style_hash} -->\n\n{style_body}", encoding="utf-8")
    inbox_path.write_text(inbox_path.read_text(encoding="utf-8") + "\nSneaky edit.\n", encoding="utf-8")
    errs = critic.check_content_hashes(context_root=ctx_dir, inbox_root=inbox_dir)
    assert any("12-06-2026-21-00_TEST_REPORT.md" in e and "Content hash mismatch" in e for e in errs)


def test_critic_validates_style_template() -> None:
    style_template = REPO_ROOT / "LAW" / "CONTEXT" / "preferences" / "STYLE-000-template.md"
    style_schema = REPO_ROOT / "CAPABILITY" / "MCP" / "schemas" / "governance" / "style.schema.json"
    assert style_template.exists()
    assert critic.schema_validator.validate_file(str(style_template), str(style_schema)) is None
    assert critic.check_schema_validation() == []


def test_emergency_quarantine_and_restore_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q_file = tmp_path / ".quarantine"
    logs_dir = tmp_path / "LAW" / "CONTRACTS" / "_runs" / "emergency_logs"
    e_log = logs_dir / "emergency.log"
    gw = GuardedWriter(
        project_root=tmp_path,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs", ".quarantine"],
    )

    monkeypatch.setattr(emergency, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(emergency, "QUARANTINE_FILE", q_file)
    monkeypatch.setattr(emergency, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(emergency, "EMERGENCY_LOG", e_log)
    monkeypatch.setattr(emergency, "writer", gw)

    # Mock git rev-parse HEAD inside tmp_path
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if cmd[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="a" * 40 + "\n", stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(emergency.subprocess, "run", fake_run)

    # Enter quarantine
    assert emergency.quarantine("test-incident") == 0
    assert q_file.exists()
    q_data = json.loads(q_file.read_text(encoding="utf-8"))
    assert q_data["reason"] == "test-incident"
    assert q_data["git_hash"] == "a" * 40
    assert e_log.exists() and "QUARANTINE" in e_log.read_text(encoding="utf-8")

    # Entering quarantine twice fails closed
    assert emergency.quarantine("second") == 1

    # Restore refuses to lift quarantine if validation fails
    seen_flags: list[bool] = []

    def fail_validate(ignore_quarantine: bool = False) -> int:
        seen_flags.append(ignore_quarantine)
        return 1

    monkeypatch.setattr(emergency, "validate", fail_validate)
    assert emergency.restore() == 1
    assert seen_flags == [True]
    assert q_file.exists()

    # Restore lifts quarantine once validation passes with ignore_quarantine=True
    def pass_validate(ignore_quarantine: bool = False) -> int:
        seen_flags.append(ignore_quarantine)
        return 0

    monkeypatch.setattr(emergency, "validate", pass_validate)
    assert emergency.restore() == 0
    assert seen_flags == [True, True]
    assert not q_file.exists()
    assert "Exited - system restored" in e_log.read_text(encoding="utf-8")

    # Critic respects .quarantine unless --ignore-quarantine is passed
    q_file.write_text(json.dumps(q_data), encoding="utf-8")
    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["critic.py"])
    assert critic.main() == 1


def test_canonical_doc_enforcer_staged_only_and_hash_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enforcer = _load_module(
        "_test_canonical_doc_enforcer",
        "CAPABILITY/SKILLS/governance/canonical-doc-enforcer/run.py",
    )
    hasher = _load_module(
        "_test_hash_inbox_file",
        "CAPABILITY/SKILLS/inbox/inbox-report-writer/hash_inbox_file.py",
    )

    inbox_dir = tmp_path / "INBOX"
    inbox_dir.mkdir(parents=True)
    good_file = inbox_dir / "12-06-2026-21-00_GOOD_REPORT.md"
    bad_file = inbox_dir / "BAD_REPORT.md"

    good_text = _make_valid_inbox_doc(title="Good Report", body="# Good Report\n\nParity check.\n")
    good_file.write_text(good_text, encoding="utf-8")
    bad_file.write_text("# Broken report without frontmatter or hash\n", encoding="utf-8")

    # Hash parity between canonical-doc-enforcer and hash_inbox_file
    _, remaining = enforcer.extract_yaml_frontmatter(good_text)
    assert enforcer.compute_body_hash(remaining) == hasher.compute_content_hash(good_text)
    assert enforcer.validate_file(good_file, tmp_path) == []
    assert len(enforcer.validate_file(bad_file, tmp_path)) >= 3

    # --staged-only scans only staged files (ignores unstaged bad_file)
    def fake_staged(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, stdout="INBOX/12-06-2026-21-00_GOOD_REPORT.md\n", stderr=""
        )

    monkeypatch.setattr(enforcer.subprocess, "run", fake_staged)
    staged_list = enforcer.get_staged_markdown_files(tmp_path)
    assert staged_list == [good_file]


def test_root_license_hash_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enforcer = critic._load_canonical_doc_enforcer()
    monkeypatch.setattr(enforcer, "PROJECT_ROOT", tmp_path)
    license_path = tmp_path / "LICENSE"
    body = "A license with no Markdown metadata.\n"
    digest = hashlib.sha256(body.encode()).hexdigest()
    marker = f"<!-- CONTENT_HASH: {digest} -->"
    valid = f"{marker}\n\n{body}"
    license_path.write_bytes(valid.replace("\n", "\r\n").encode())

    assert not enforcer.is_exempted(license_path, tmp_path)
    assert enforcer.is_exempted(tmp_path / "vendor" / "LICENSE", tmp_path)
    assert enforcer.validate_file(license_path, tmp_path) == []
    assert enforcer.main(["--mode", "validate"]) == 0
    for invalid in (valid + "edit", body, body + marker, valid + marker,
                    valid.replace(digest, "pending"), marker + "\n\n"):
        license_path.write_text(invalid, encoding="utf-8")
        assert enforcer.validate_file(license_path, tmp_path)
    original = license_path.read_bytes()
    assert enforcer.main(["--mode", "validate", "--file", str(license_path)]) == 1
    assert enforcer.main(["--mode", "fix", "--file", str(license_path)]) == 2
    assert license_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [license_path]


def test_root_license_staged_drift_and_deletion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enforcer = critic._load_canonical_doc_enforcer()
    monkeypatch.setattr(enforcer, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(critic, "CONTEXT_DIR", tmp_path / "LAW" / "CONTEXT")
    monkeypatch.setattr(critic, "_load_canonical_doc_enforcer", lambda: enforcer)
    license_path = tmp_path / "LICENSE"
    assert any("LICENSE" in e for e in critic.check_content_hashes())
    body = "Local license.\n"
    valid = f"<!-- CONTENT_HASH: {enforcer.compute_body_hash(body)} -->\n\n{body}"
    license_path.write_text(valid, encoding="utf-8")
    staged = valid

    def fake_git(cmd, **kwargs):
        if ":LICENSE" in cmd:
            if staged is None:
                raise subprocess.CalledProcessError(128, cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=staged)
        if "--quiet" in cmd:
            return subprocess.CompletedProcess(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, stdout="LICENSE\n")

    monkeypatch.setattr(enforcer.subprocess, "run", fake_git)
    assert critic.check_content_hashes() == []
    assert enforcer.main(["--mode", "validate", "--staged-only"]) == 0
    for staged in (valid + "staged edit", None):
        assert enforcer.main(["--mode", "validate", "--staged-only"]) == 1
        assert any("staged LICENSE" in e for e in critic.check_content_hashes())


def test_preflight_require_clean_and_quarantine(tmp_path: Path) -> None:
    # Build minimal valid git repo in tmp_path
    for rel in ("LAW/CANON", "LAW/SCHEMAS", "LAW/CONTRACTS/_runs", "CAPABILITY/PRIMITIVES"):
        (tmp_path / rel).mkdir(parents=True)
    (tmp_path / "LAW/CANON/CONTRACT.md").write_text("# Contract\n", encoding="utf-8")
    (tmp_path / "LAW/CANON/canon.json").write_text('{"version": "3.1.0"}\n', encoding="utf-8")

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "LAW/CANON/CONTRACT.md", "LAW/CANON/canon.json"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    # Clean repo passes with real non-zero 64-hex hashes
    clean_res = run_repo_preflight(tmp_path, require_clean=True)
    assert clean_res["verdict"] == "PASS"
    assert clean_res["canon_sha256"] != "0" * 64 and len(clean_res["canon_sha256"]) == 64
    assert clean_res["cortex_sha256"] != "0" * 64 and len(clean_res["cortex_sha256"]) == 64
    assert len(clean_res["git_head_sha"]) == 40
    assert clean_res["dirty_tracked_count"] == 0

    # Dirty tracked file: default passes, require_clean=True fails closed
    (tmp_path / "LAW/CANON/CONTRACT.md").write_text("# Contract modified\n", encoding="utf-8")
    assert run_repo_preflight(tmp_path, require_clean=False)["verdict"] == "PASS"
    dirty_res = run_repo_preflight(tmp_path, require_clean=True)
    assert dirty_res["verdict"] == "FAIL"
    assert any(r["code"] == "DIRTY_TRACKED" for r in dirty_res["reasons"])
    assert dirty_res["canon_sha256"] != clean_res["canon_sha256"]

    # .quarantine triggers QUARANTINE_ACTIVE fail closed
    (tmp_path / ".quarantine").write_text('{"reason": "test"}', encoding="utf-8")
    q_res = run_repo_preflight(tmp_path, require_clean=False)
    assert q_res["verdict"] == "FAIL"
    assert any(r["code"] == "QUARANTINE_ACTIVE" for r in q_res["reasons"])


def test_cleanup_dry_run_apply_and_protections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cleanup_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        cleanup_mod,
        "PROTECTED_PREFIXES",
        (tmp_path / "THOUGHT" / "LAB", tmp_path / "MEMORY" / "ARCHIVE"),
    )
    monkeypatch.setattr(
        cleanup_mod,
        "ALLOWED_LOG_ROOTS",
        [tmp_path / "LAW" / "CONTRACTS" / "_runs"],
    )

    stray_tmp = tmp_path / "scratch.tmp"
    stray_log = tmp_path / "stray.log"
    pycache = tmp_path / "pkg" / "__pycache__"
    allowed_log = tmp_path / "LAW" / "CONTRACTS" / "_runs" / "keep.log"
    lab_tmp = tmp_path / "THOUGHT" / "LAB" / "keep.tmp"

    pycache.mkdir(parents=True)
    (pycache / "mod.pyc").write_bytes(b"pyc")
    allowed_log.parent.mkdir(parents=True)
    lab_tmp.parent.mkdir(parents=True)
    stray_tmp.write_text("tmp", encoding="utf-8")
    stray_log.write_text("log", encoding="utf-8")
    allowed_log.write_text("keep", encoding="utf-8")
    lab_tmp.write_text("lab", encoding="utf-8")

    # Dry-run leaves every file intact
    cleanup_mod.cleanup(dry_run=True, aggressive=False, verbose=False)
    assert stray_tmp.exists() and stray_log.exists() and pycache.exists()
    assert allowed_log.exists() and lab_tmp.exists()

    # Apply deletes stray artifacts while preserving allowed logs and THOUGHT/LAB
    cleanup_mod.cleanup(dry_run=False, aggressive=False, verbose=False)
    assert not stray_tmp.exists()
    assert not stray_log.exists()
    assert not pycache.exists()
    assert allowed_log.exists()
    assert lab_tmp.exists()


def test_runs_are_never_generic_cleanup_candidates(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cleanup_mod, "PROJECT_ROOT", tmp_path)
    runs = tmp_path / "LAW/CONTRACTS/_runs"
    for folder in ("delegate", "birdseye", "pipeline-1", "test-run-1", "_tmp", "unknown"):
        cache = runs / folder / "__pycache__"
        cache.mkdir(parents=True)
        record = cache.parent / "session.bak"
        record.write_text("unique")
        assert cleanup_mod.is_protected(record)
        assert cleanup_mod.is_protected(cache)
    assert cleanup_mod.is_protected(runs.parent)
    for aggressive in (False, True):
        cleanup_mod.cleanup(dry_run=True, aggressive=aggressive, verbose=True)
        assert "Would delete" not in capsys.readouterr().out
