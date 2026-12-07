"""Regression tests for Python canon-governance gate in CAPABILITY/TOOLS/governance/critic.py (ported from check-canon-governance.js per ADR-046)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CRITIC_SCRIPT = REPO_ROOT / "CAPABILITY" / "TOOLS" / "governance" / "critic.py"


def _run_canon_check(changed_paths: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("CANON_GOVERNANCE_SCOPE", None)
    env.pop("CANON_GOVERNANCE_DIFF_RANGE", None)
    env["CANON_GOVERNANCE_CHANGED_PATHS"] = "\n".join(changed_paths)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(CRITIC_SCRIPT), "--canon-governance-only"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_behavior_change_without_changelog_blocks() -> None:
    res = _run_canon_check(["CAPABILITY/TOOLS/ags.py"])
    assert res.returncode != 0
    assert "CHANGELOG.md REQUIRED" in (res.stdout + res.stderr)


def test_behavior_change_with_changelog_passes() -> None:
    res = _run_canon_check(["CAPABILITY/TOOLS/ags.py", "CHANGELOG.md"])
    assert res.returncode == 0
    assert "GOVERNANCE CHECK PASSED" in res.stdout


def test_workflow_change_requires_changelog() -> None:
    fail = _run_canon_check([".github/workflows/contracts.yml"])
    assert fail.returncode != 0
    ok = _run_canon_check([".github/workflows/contracts.yml", "CHANGELOG.md"])
    assert ok.returncode == 0


def test_canon_rule_change_requires_changelog() -> None:
    fail = _run_canon_check(["LAW/CANON/CONSTITUTION/CONTRACT.md"])
    assert fail.returncode != 0
    ok = _run_canon_check(["LAW/CANON/CONSTITUTION/CONTRACT.md", "CHANGELOG.md"])
    assert ok.returncode == 0


def test_decision_change_requires_changelog() -> None:
    fail = _run_canon_check(["LAW/CONTEXT/decisions/ADR-046-governance-deslopification.md"])
    assert fail.returncode != 0
    ok = _run_canon_check(["LAW/CONTEXT/decisions/ADR-046-governance-deslopification.md", "CHANGELOG.md"])
    assert ok.returncode == 0


def test_canon_archive_exempt_from_rule_changelog_gate() -> None:
    res = _run_canon_check(["LAW/CANON/archive/FORMULA.md"])
    assert res.returncode == 0


def test_pure_lab_payload_change_exempt_from_main_changelog() -> None:
    res = _run_canon_check(["THOUGHT/LAB/CAT_CAS/experiment.py"])
    assert res.returncode == 0
