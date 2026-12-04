"""Unit tests for LAW/CONTRACTS/runner.py (discovery, fail-closed INV-018, parallel determinism)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from LAW.CONTRACTS import runner


def _make_skill(
    skills_root: Path,
    rel_dir: str,
    *,
    run_code: str,
    validate_code: str | None = None,
    fixture_name: str = "basic",
    input_data: dict | None = None,
    expected_data: dict | None = None,
) -> Path:
    skill_dir = skills_root / rel_dir
    fix_dir = skill_dir / "fixtures" / fixture_name
    fix_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "run.py").write_text(run_code, encoding="utf-8")
    if validate_code is not None:
        (skill_dir / "validate.py").write_text(validate_code, encoding="utf-8")
    (fix_dir / "input.json").write_text(json.dumps(input_data or {"ok": True}), encoding="utf-8")
    if expected_data is not None:
        (fix_dir / "expected.json").write_text(json.dumps(expected_data), encoding="utf-8")
    return skill_dir


ECHO_RUN = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "data = json.loads(Path(sys.argv[1]).read_text())\n"
    "Path(sys.argv[2]).write_text(json.dumps(data))\n"
)

EXACT_VALIDATE = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "a = json.loads(Path(sys.argv[1]).read_text())\n"
    "e = json.loads(Path(sys.argv[2]).read_text())\n"
    "sys.exit(0 if a == e else 1)\n"
)


def test_iter_skill_inputs_discovers_top_level_and_categorized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skills = tmp_path / "SKILLS"
    _make_skill(skills, "top-skill", run_code=ECHO_RUN, expected_data={"ok": True})
    _make_skill(skills, "governance/cat-skill", run_code=ECHO_RUN, expected_data={"ok": True})
    _make_skill(skills, "_TEMPLATE", run_code=ECHO_RUN, expected_data={"ok": True})

    monkeypatch.setattr(runner, "SKILLS_DIR", skills)
    found = [sdir.name for sdir, _ in runner.iter_skill_inputs()]
    assert found == ["cat-skill", "top-skill"]


def test_missing_expected_json_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skills = tmp_path / "SKILLS"
    _make_skill(skills, "broken-skill", run_code=ECHO_RUN, expected_data=None)

    monkeypatch.setattr(runner, "SKILLS_DIR", skills)
    monkeypatch.setattr(runner, "FIXTURES_DIR", tmp_path / "NO_CONTRACT_FIXTURES")
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "_runs")

    results = runner.run_fixtures(quiet=True, workers=1)
    assert len(results) == 1
    assert results[0].status == "failed"
    assert results[0].error == "Missing expected.json"


def test_failing_run_and_failing_validate_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skills = tmp_path / "SKILLS"
    _make_skill(
        skills,
        "a-exec-fail",
        run_code="import sys; sys.stderr.write('boom'); sys.exit(2)\n",
        validate_code=EXACT_VALIDATE,
        expected_data={"ok": True},
    )
    _make_skill(
        skills,
        "b-val-fail",
        run_code=ECHO_RUN,
        validate_code=EXACT_VALIDATE,
        input_data={"ok": False},
        expected_data={"ok": True},
    )
    _make_skill(
        skills,
        "c-pass",
        run_code=ECHO_RUN,
        validate_code=EXACT_VALIDATE,
        input_data={"ok": True},
        expected_data={"ok": True},
    )

    monkeypatch.setattr(runner, "SKILLS_DIR", skills)
    monkeypatch.setattr(runner, "FIXTURES_DIR", tmp_path / "NO_CONTRACT_FIXTURES")
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "_runs")

    serial = runner.run_fixtures(quiet=True, workers=1)
    parallel = runner.run_fixtures(quiet=True, workers=4)

    assert [(r.name, r.status) for r in serial] == [
        ("a-exec-fail/basic", "failed"),
        ("b-val-fail/basic", "failed"),
        ("c-pass/basic", "passed"),
    ]
    assert [(r.name, r.status) for r in parallel] == [(r.name, r.status) for r in serial]
