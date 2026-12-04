#!/usr/bin/env python3

"""
Contract runner for the Agent Governance System.

This script discovers and runs fixtures under `LAW/CONTRACTS/fixtures/`
and skill fixtures under `CAPABILITY/SKILLS/*/fixtures/` (both top-level and
categorized skills). A fixture consists of `input.json` and `expected.json`.
Missing `expected.json` fails closed (INV-018).

Distinct skills execute concurrently (default: up to 4 workers) while multiple
fixtures within the same skill run serially to prevent intra-skill temp-dir
collisions. Output and results are emitted in deterministic sorted order.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Literal, Optional, Tuple


@dataclass
class FixtureResult:
    name: str
    status: Literal["passed", "failed", "skipped"]
    duration_ms: int
    error: Optional[str] = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = Path(__file__).parent / "fixtures"
SKILLS_DIR = PROJECT_ROOT / "CAPABILITY" / "SKILLS"
RUNS_DIR = Path(__file__).parent / "_runs"
DEFAULT_VALIDATE = SKILLS_DIR / "_TEMPLATE" / "validate.py"


def run_process(args: List[str], *, cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
    )


def run_validation(validate_script: Path, actual_path: Path, expected_path: Path) -> subprocess.CompletedProcess:
    return run_process([
        sys.executable,
        str(validate_script),
        str(actual_path),
        str(expected_path),
    ])


def iter_contract_inputs() -> List[Path]:
    if not FIXTURES_DIR.exists():
        return []
    return sorted(FIXTURES_DIR.rglob("input.json"))


def iter_skill_inputs() -> List[Tuple[Path, Path]]:
    fixtures: List[Tuple[Path, Path]] = []
    if not SKILLS_DIR.exists():
        return fixtures
    for entry in sorted(SKILLS_DIR.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        # Support both top-level skills (CAPABILITY/SKILLS/<skill>/fixtures)
        # and categorized skills (CAPABILITY/SKILLS/<category>/<skill>/fixtures).
        direct_fixtures = entry / "fixtures"
        if direct_fixtures.exists() and (entry / "run.py").exists():
            for input_path in sorted(direct_fixtures.rglob("input.json")):
                fixtures.append((entry, input_path))
            continue
        for skill_dir in sorted(entry.iterdir()):
            if not skill_dir.is_dir() or skill_dir.name.startswith("_"):
                continue
            fixtures_root = skill_dir / "fixtures"
            if not fixtures_root.exists():
                continue
            for input_path in sorted(fixtures_root.rglob("input.json")):
                fixtures.append((skill_dir, input_path))
    return fixtures


def run_contract_fixture(input_path: Path, quiet: bool = False) -> Tuple[FixtureResult, str]:
    fixture_dir = input_path.parent
    fixture_name = str(fixture_dir.relative_to(FIXTURES_DIR))
    expected = fixture_dir / "expected.json"
    lines: List[str] = []

    if not expected.exists():
        if not quiet:
            lines.append(f"!!! FAILURE (MISSING EXPECTED): {fixture_dir}: no expected.json")
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=0,
                error="Missing expected.json",
            ),
            "\n".join(lines),
        )

    if not DEFAULT_VALIDATE.exists():
        if not quiet:
            lines.append(f"Missing default validator at {DEFAULT_VALIDATE}")
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=0,
                error="Missing default validator",
            ),
            "\n".join(lines),
        )

    if not quiet:
        lines.append(f"Running contract fixture in {fixture_dir}.")

    start = time.perf_counter()
    result = run_validation(DEFAULT_VALIDATE, input_path, expected)
    elapsed = time.perf_counter() - start
    duration_ms = int(elapsed * 1000)

    if result.returncode != 0:
        if not quiet:
            if result.stdout:
                lines.append(result.stdout.rstrip())
            if result.stderr:
                lines.append(result.stderr.rstrip())
            lines.append(f"!!! FAILURE: {fixture_dir} !!!")
        error_msg = result.stderr.strip() if result.stderr.strip() else "Validation failed"
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=duration_ms,
                error=error_msg,
            ),
            "\n".join(lines),
        )

    if not quiet:
        if result.stdout:
            lines.append(result.stdout.rstrip())
        lines.append(f"[contracts/runner] OK ({elapsed:.2f}s)")
    return (
        FixtureResult(name=fixture_name, status="passed", duration_ms=duration_ms),
        "\n".join(lines),
    )


def run_skill_fixture(skill_dir: Path, input_path: Path, quiet: bool = False) -> Tuple[FixtureResult, str]:
    fixture_dir = input_path.parent
    relative_fixture = fixture_dir.relative_to(skill_dir / "fixtures")
    fixture_name = f"{skill_dir.name}/{relative_fixture}"
    expected = fixture_dir / "expected.json"
    lines: List[str] = []

    if not expected.exists():
        if not quiet:
            lines.append(f"!!! FAILURE (MISSING EXPECTED): {fixture_dir}: no expected.json")
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=0,
                error="Missing expected.json",
            ),
            "\n".join(lines),
        )

    run_script = skill_dir / "run.py"
    validate_script = skill_dir / "validate.py"
    if not run_script.exists():
        if not quiet:
            lines.append(f"Missing run.py for skill {skill_dir.name} at {run_script}")
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=0,
                error="Missing run.py",
            ),
            "\n".join(lines),
        )

    if not validate_script.exists():
        validate_script = DEFAULT_VALIDATE

    output_dir = RUNS_DIR / "_tmp" / "fixtures" / skill_dir.name / relative_fixture
    output_dir.mkdir(parents=True, exist_ok=True)
    actual_path = output_dir / "actual.json"

    if not quiet:
        lines.append(f"Running skill fixture in {fixture_dir}.")

    fixture_start = time.perf_counter()
    exec_proc = run_process(
        [
            sys.executable,
            "-u",
            str(run_script),
            str(input_path),
            str(actual_path),
        ],
        cwd=PROJECT_ROOT,
    )

    if exec_proc.returncode != 0:
        elapsed = time.perf_counter() - fixture_start
        duration_ms = int(elapsed * 1000)
        if not quiet:
            if exec_proc.stdout:
                lines.append(exec_proc.stdout.rstrip())
            if exec_proc.stderr:
                lines.append(exec_proc.stderr.rstrip())
            lines.append(f"!!! FAILURE (EXEC): {fixture_dir} !!!")
        err_detail = (exec_proc.stderr or exec_proc.stdout or "Execution failed").strip()
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=duration_ms,
                error=err_detail[:300] or "Execution failed",
            ),
            "\n".join(lines),
        )

    exec_elapsed = time.perf_counter() - fixture_start
    if not quiet and exec_proc.stdout:
        lines.append(exec_proc.stdout.rstrip())

    validate_start = time.perf_counter()
    result = run_validation(validate_script, actual_path, expected)
    validate_elapsed = time.perf_counter() - validate_start
    total_elapsed = time.perf_counter() - fixture_start
    duration_ms = int(total_elapsed * 1000)

    if result.returncode != 0:
        if not quiet:
            if result.stdout:
                lines.append(result.stdout.rstrip())
            if result.stderr:
                lines.append(result.stderr.rstrip())
            lines.append(f"!!! FAILURE (VAL): {fixture_dir} !!!")
        error_msg = result.stderr.strip() if result.stderr.strip() else "Validation failed"
        return (
            FixtureResult(
                name=fixture_name,
                status="failed",
                duration_ms=duration_ms,
                error=error_msg,
            ),
            "\n".join(lines),
        )

    if not quiet:
        if result.stdout:
            lines.append(result.stdout.rstrip())
        lines.append(
            f"[contracts/runner] OK (exec={exec_elapsed:.2f}s, validate={validate_elapsed:.2f}s, total={total_elapsed:.2f}s)"
        )
    return (
        FixtureResult(name=fixture_name, status="passed", duration_ms=duration_ms),
        "\n".join(lines),
    )


def matches_filter(fixture_name: str, pattern: Optional[str]) -> bool:
    if pattern is None:
        return True
    return pattern.lower() in fixture_name.lower()


def _default_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def run_fixtures(
    filter_pattern: Optional[str] = None,
    quiet: bool = False,
    workers: Optional[int] = None,
) -> List[FixtureResult]:
    """Run all matching fixtures and return results in deterministic order."""
    max_workers = _default_workers() if workers is None else max(1, int(workers))

    # Build ordered work groups: each contract fixture is its own group; skill fixtures
    # are grouped by skill_dir so multiple fixtures for the same skill never race.
    groups: List[Tuple[str, List[Tuple[str, Optional[Path], Path]]]] = []

    for input_path in iter_contract_inputs():
        fixture_dir = input_path.parent
        fixture_name = str(fixture_dir.relative_to(FIXTURES_DIR))
        if matches_filter(fixture_name, filter_pattern):
            groups.append((f"contract:{fixture_name}", [("contract", None, input_path)]))

    skill_groups: Dict[Path, List[Tuple[str, Optional[Path], Path]]] = {}
    skill_order: List[Path] = []
    for skill_dir, input_path in iter_skill_inputs():
        fixture_dir = input_path.parent
        relative_fixture = fixture_dir.relative_to(skill_dir / "fixtures")
        fixture_name = f"{skill_dir.name}/{relative_fixture}"
        if matches_filter(fixture_name, filter_pattern):
            if skill_dir not in skill_groups:
                skill_groups[skill_dir] = []
                skill_order.append(skill_dir)
            skill_groups[skill_dir].append(("skill", skill_dir, input_path))

    for skill_dir in skill_order:
        groups.append((f"skill:{skill_dir}", skill_groups[skill_dir]))

    def _run_group(items: List[Tuple[str, Optional[Path], Path]]) -> List[Tuple[FixtureResult, str]]:
        out: List[Tuple[FixtureResult, str]] = []
        for kind, sdir, ipath in items:
            if kind == "contract":
                out.append(run_contract_fixture(ipath, quiet=quiet))
            else:
                assert sdir is not None
                out.append(run_skill_fixture(sdir, ipath, quiet=quiet))
        return out

    results: List[FixtureResult] = []
    if max_workers == 1 or len(groups) <= 1:
        group_outputs = [_run_group(items) for _, items in groups]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(groups))) as pool:
            futures = [pool.submit(_run_group, items) for _, items in groups]
            group_outputs = [f.result() for f in futures]

    for batch in group_outputs:
        for res, log_text in batch:
            if not quiet and log_text:
                print(log_text, flush=True)
            results.append(res)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Contract runner for the Agent Governance System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--json", action="store_true", help="Output results as JSON array")
    parser.add_argument(
        "--filter",
        type=str,
        metavar="PATTERN",
        help="Run only fixtures whose name contains PATTERN (case-insensitive)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max concurrent skill workers (default: min(4, cpu_count))",
    )

    args = parser.parse_args()
    results = run_fixtures(filter_pattern=args.filter, quiet=args.json, workers=args.workers)

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        failures = sum(1 for r in results if r.status == "failed")
        if failures:
            print(f"\n{failures} fixture(s) failed.")
            print("FAILED FIXTURES:")
            for result in results:
                if result.status == "failed":
                    print(f"  - {result.name}: {result.error}")
            sys.exit(1)
        print("All fixtures passed")

    failures = sum(1 for r in results if r.status == "failed")
    sys.exit(1 if failures > 0 else 0)


if __name__ == "__main__":
    main()
