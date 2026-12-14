"""Tan deterministic harness.

Covers three surfaces:

1. ``deterministic_guardrails.check_file_source`` catches every ARCH rule with
   actionable fix guidance, and the live repository scans clean.
2. The three opt-in Tan skills (``correct-escalate``, ``interrogate-diff``,
   ``prose-ablation``) declare opt-in frontmatter, pass their contract
   fixtures, and reject invalid inputs.
3. ``NAVIGATION/maps/FEATURE_MAP.md`` exists and lists the key surfaces.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GUARDRAILS_PATH = REPO_ROOT / "CAPABILITY" / "TOOLS" / "governance" / "deterministic_guardrails.py"
RUNNER_PATH = REPO_ROOT / "LAW" / "CONTRACTS" / "runner.py"
SKILLS_ROOT = REPO_ROOT / "CAPABILITY" / "SKILLS" / "governance"
FEATURE_MAP_PATH = REPO_ROOT / "NAVIGATION" / "maps" / "FEATURE_MAP.md"

NEW_SKILLS = ("correct-escalate", "interrogate-diff", "prose-ablation")

# Built by concatenation so the harness itself never carries a workaround marker.
_HACK_MARKER = "# " + "HA" + "CK: temporary patch"

GUARDRAIL_CASES = {
    "ARCH-001": ("CAPABILITY/MCP/bad_boundary.py", "import THOUGHT.LAB.CAT_CAS\n"),
    "ARCH-002": (
        "CAPABILITY/TOOLS/bad_except.py",
        "try:\n    value = 1\nexcept:\n    value = 0\n",
    ),
    "ARCH-003": ("CAPABILITY/TESTBENCH/01_core/bad_import.py", "import torch\n"),
    "ARCH-004": (
        "CAPABILITY/SKILLS/governance/bad_write/run.py",
        "open('out.json', 'w')\n",
    ),
    "ARCH-005": ("CAPABILITY/MCP/bad_marker.py", "value = 1  " + _HACK_MARKER + "\n"),
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _skill_module(skill: str):
    return _load_module(
        SKILLS_ROOT / skill / "run.py",
        "_ags_tan_" + skill.replace("-", "_"),
    )


# ---------------------------------------------------------------------------
# 1. Deterministic guardrails
# ---------------------------------------------------------------------------


def test_guardrails_catch_every_rule_with_fix_guidance():
    guardrails = _load_module(GUARDRAILS_PATH, "_ags_tan_guardrails_rules")
    for rule_id, (relpath, source) in GUARDRAIL_CASES.items():
        findings = guardrails.check_file_source(relpath, source)
        matches = [finding for finding in findings if finding.rule_id == rule_id]
        assert matches, f"{rule_id} did not fire for {relpath}"
        for finding in matches:
            assert isinstance(finding.fix, str)
            assert len(finding.fix) >= 20, f"{rule_id} fix guidance is too short"


def test_guardrails_pass_on_live_repo():
    guardrails = _load_module(GUARDRAILS_PATH, "_ags_tan_guardrails_live")
    report = guardrails.run_guardrails(REPO_ROOT, include_advisories=True)
    assert report["error_count"] == 0, json.dumps(report["errors"][:10], indent=2)


def test_guardrails_filter_only_ignored_run_outputs(tmp_path, monkeypatch):
    guard = _load_module(GUARDRAILS_PATH, "_ags_tan_guardrails_discovery")
    scratch = "LAW/CONTRACTS/_runs/_tmp/"
    ignored = scratch + "third party/check_gauss.py"
    indexed = scratch + "added.py"
    visible = scratch + "visible.py"
    outside = "LAW/CONTRACTS/_runs/_tmp_other/source.py"
    for name in (ignored, indexed, visible, outside):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("print 'legacy'\n", encoding="utf-8")

    calls = []

    def git(cmd, *, cwd, input, capture_output):
        calls.append(cmd)
        assert cmd == ["git", "check-ignore", "--stdin", "-z"]
        assert cwd == tmp_path and capture_output
        assert set(input.decode().split("\0")) == {ignored, indexed, visible, ""}
        return subprocess.CompletedProcess(cmd, 0, (ignored + "\0").encode(), b"")

    monkeypatch.setattr(guard.subprocess, "run", git)
    report = guard.run_guardrails(tmp_path)
    assert report["files_scanned"] == 3
    assert {error["path"] for error in report["errors"]} == {indexed, visible, outside}
    explicit = guard.run_guardrails(tmp_path, paths=[ignored])
    assert explicit["errors"][0]["rule_id"] == "ARCH-000"
    assert len(calls) == 1


@pytest.mark.parametrize("status", [1, 128, None])
def test_guardrails_scan_run_files_unless_git_confirms_ignored(tmp_path, monkeypatch, status):
    guard = _load_module(GUARDRAILS_PATH, "_ags_tan_guardrails_fallback")
    path = tmp_path / "LAW/CONTRACTS/_runs/_tmp/build/broken.py"
    path.parent.mkdir(parents=True)
    path.write_text("print 'legacy'\n", encoding="utf-8")

    def git(cmd, **kwargs):
        if status is None:
            raise FileNotFoundError("git")
        return subprocess.CompletedProcess(cmd, status, kwargs["input"], b"")

    monkeypatch.setattr(guard.subprocess, "run", git)
    report = guard.run_guardrails(tmp_path)
    assert report["error_count"] == 1
    assert report["errors"][0]["rule_id"] == "ARCH-000"


# ---------------------------------------------------------------------------
# 2. Opt-in Tan skills
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skill", NEW_SKILLS)
def test_new_skill_is_opt_in_and_documented(skill):
    manifest = SKILLS_ROOT / skill / "SKILL.md"
    assert manifest.exists(), f"missing {manifest}"
    text = manifest.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{skill} SKILL.md must start with YAML frontmatter"
    assert f"name: {skill}" in text
    assert "disable-model-invocation: true" in text
    assert text.count("**required_canon_version:** >=3.0.0") >= 2
    assert (SKILLS_ROOT / skill / "run.py").exists()
    assert (SKILLS_ROOT / skill / "validate.py").exists()


@pytest.mark.parametrize("skill", NEW_SKILLS)
def test_new_skill_fixture_passes(skill):
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--filter", skill],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_correct_escalate_rejects_unproven_bug():
    module = _skill_module("correct-escalate")
    result = module.evaluate(
        {
            "mistake_id": "MISTAKE-TEST-UNPROVEN",
            "symptom": "Guardrail accepted a bug it never caught.",
            "root_cause": "The proposed layer has no historical reproduction.",
            "proposed_layer": "behavior_test",
            "lower_layers_infeasible_reason": "",
            "caught_historical_bug": False,
            "guardrail_ref": "fixture",
            "obsolete_prose_refs": [],
        }
    )
    assert result["accepted"] is False
    assert result["escalation_verdict"] == "REJECTED"
    assert any(
        "TAN_PROOF_REQUIREMENT" in reason for reason in result["rejection_reasons"]
    )


def test_interrogate_diff_discards_speculation():
    module = _skill_module("interrogate-diff")
    result = module.evaluate(
        {
            "target_ref": "fixture@deadbeef",
            "reviewer_model_family": "gemini",
            "author_model_family": "claude",
            "execute_commands": False,
            "findings": [
                {
                    "id": "F-SPEC-1",
                    "title": "This might be slow under load",
                    "severity": "low",
                    "repro_cmd": "",
                    "repro_exit_code": None,
                    "repro_evidence": "",
                },
                {
                    "id": "F-SPEC-2",
                    "title": "A command that already passes",
                    "severity": "medium",
                    "repro_cmd": "python3 -c 'pass'",
                    "repro_exit_code": 0,
                    "repro_evidence": "",
                },
            ],
        }
    )
    assert result["survived_count"] == 0
    assert result["discarded_count"] == 2
    assert result["survived_findings"] == []
    reasons = {
        finding["discard_reason"].split(":", 1)[0]
        for finding in result["discarded_speculation"]
    }
    assert reasons == {"NO_REPRO_COMMAND", "UNPROVEN"}
    assert result["cross_family_verified"] is True


def test_prose_ablation_rejects_same_family_judge():
    module = _skill_module("prose-ablation")
    result = module.evaluate(
        {
            "mode": "score",
            "author_family": "claude",
            "judge_family": "claude",
            "seed": 42,
            "threshold_lift": 0.05,
            "arm_scores": {
                "arm_full": 0.80,
                "arm_domain_only": 0.75,
                "arm_minimal_root": 0.70,
            },
        }
    )
    assert result["cross_family_judge"] is False
    assert result["judge_valid"] is False
    assert result["accepted"] is False
    assert any(
        "CROSS_FAMILY_JUDGE_REQUIRED" in reason
        for reason in result["rejection_reasons"]
    )


# ---------------------------------------------------------------------------
# 3. Feature map
# ---------------------------------------------------------------------------


def test_feature_map_lists_key_surfaces():
    assert FEATURE_MAP_PATH.exists(), f"missing {FEATURE_MAP_PATH}"
    text = FEATURE_MAP_PATH.read_text(encoding="utf-8")
    for surface in (
        "correct-escalate",
        "interrogate-diff",
        "prose-ablation",
        "deterministic_guardrails.py",
        "runner.py",
        "critic.py",
        "CAPABILITY/SKILLS/governance/",
    ):
        assert surface in text, f"FEATURE_MAP.md does not list {surface}"
