#!/usr/bin/env python3
"""Clean-exact-head replay and promotion for Exp 51 evidence.

Modes:

``run``
    Requires a clean worktree, executes the focused tests and five frozen experiments,
    and writes validated evidence into ignored ``replay/_staging/<commit>/``.

``promote``
    Requires the same clean exact head, copies validated staged evidence into the
    tracked ``artifacts/`` directory, and writes ``replay/EXACT_HEAD_REPLAY.json``.

``check``
    Verifies the tracked replay record and promoted artifacts without modification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


FRONTIER_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = FRONTIER_ROOT / "src"
REPLAY_ROOT = FRONTIER_ROOT / "replay"
TRACKED_ARTIFACT_ROOT = FRONTIER_ROOT / "artifacts"
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"
RUN_SCRIPTS = (
    "zero_closure_experiment.py",
    "round_continuation_experiment.py",
    "torus_lift_experiment.py",
    "public_fixed_point_map_experiment.py",
    "production_rp9_smoke.py",
)
ARTIFACT_NAMES = (
    "exp51_zero_closure_toy_ladder_v1.json",
    "exp51_round_prefix_continuation_v1.json",
    "exp51_torus_zero_closure_v1.json",
    "exp51_public_zero_test_fixed_point_map_v1.json",
    "exp51_production_rp9_smoke_v1.json",
)


class ReplayError(RuntimeError):
    """Raised when exact-head replay custody fails."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def payload_digest(payload: dict[str, Any], digest_field: str) -> str:
    clean = {key: value for key, value in payload.items() if key != digest_field}
    return hashlib.sha256(canonical_json(clean)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=FRONTIER_ROOT,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        output = getattr(exc, "output", "")
        raise ReplayError(f"git {' '.join(args)} failed: {output}") from exc


def require_clean_head() -> tuple[str, str]:
    status = git("status", "--porcelain")
    if status:
        raise ReplayError(f"worktree must be clean before exact-head replay:\n{status}")
    return git("rev-parse", "HEAD"), git("branch", "--show-current")


def run_command(command: list[str], *, environment: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        command,
        cwd=FRONTIER_ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode != 0:
        raise ReplayError(
            f"command failed rc={result.returncode}: {' '.join(command)}\n{result.stdout}"
        )
    return result.stdout


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReplayError(f"JSON root must be an object: {path}")
    return value


def validate_artifact(path: Path, expected_commit: str) -> dict[str, Any]:
    payload = load_json(path)
    if payload.get("specification_digest") != SPECIFICATION_DIGEST:
        raise ReplayError(f"specification digest mismatch: {path.name}")
    repository = payload.get("repository")
    if not isinstance(repository, dict):
        raise ReplayError(f"missing repository record: {path.name}")
    if repository.get("commit") != expected_commit:
        raise ReplayError(
            f"artifact commit mismatch {path.name}: {repository.get('commit')} != {expected_commit}"
        )
    if repository.get("working_tree_clean_before_artifact") is not True:
        raise ReplayError(f"artifact was not generated from a clean worktree: {path.name}")
    observed = str(payload.get("artifact_digest", ""))
    expected = payload_digest(payload, "artifact_digest")
    if observed != expected:
        raise ReplayError(f"artifact digest mismatch {path.name}: {observed} != {expected}")
    return {
        "name": path.name,
        "artifact_digest": observed,
        "file_sha256": file_sha256(path),
        "result_class": payload.get("aggregate", {}).get(
            "result_class", payload.get("result_class")
        ),
        "claim_ceiling": payload.get("aggregate", {}).get(
            "claim_ceiling", payload.get("claim_ceiling")
        ),
    }


def staging_directory(commit: str) -> Path:
    return REPLAY_ROOT / "_staging" / commit


def replay_manifest_path(commit: str) -> Path:
    return staging_directory(commit) / "REPLAY_MANIFEST.json"


def run_replay() -> int:
    commit, branch = require_clean_head()
    destination = staging_directory(commit)
    if destination.exists() and any(destination.iterdir()):
        raise ReplayError(
            f"staging directory already contains evidence; preserve or remove it explicitly: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    commands: list[dict[str, str]] = []
    source_command = [
        sys.executable,
        str(FRONTIER_ROOT.parent / "shared" / "source_freeze" / "manifest.py"),
        str(FRONTIER_ROOT / "source_manifest.json"),
    ]
    commands.append(
        {
            "command": " ".join(source_command),
            "output": run_command(source_command),
        }
    )
    test_command = [sys.executable, "-m", "pytest", "tests", "-q"]
    commands.append(
        {
            "command": " ".join(test_command),
            "output": run_command(test_command),
        }
    )

    environment = os.environ.copy()
    environment["EXP51_ARTIFACT_ROOT"] = str(destination)
    for script in RUN_SCRIPTS:
        command = [sys.executable, str(SRC_ROOT / script)]
        commands.append(
            {
                "command": " ".join(command),
                "output": run_command(command, environment=environment),
            }
        )
        if git("status", "--porcelain"):
            raise ReplayError(f"ignored replay output polluted Git state after {script}")

    artifact_records = [
        validate_artifact(destination / name, commit)
        for name in ARTIFACT_NAMES
    ]
    manifest: dict[str, Any] = {
        "schema_version": "exp51.exact_head_replay.v1",
        "source_commit": commit,
        "source_branch": branch,
        "specification_digest": SPECIFICATION_DIGEST,
        "python": sys.version,
        "commands": commands,
        "artifacts": artifact_records,
        "working_tree_clean_after_replay": git("status", "--porcelain") == "",
    }
    manifest["manifest_digest"] = payload_digest(manifest, "manifest_digest")
    replay_manifest_path(commit).write_bytes(
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )
    print(f"EXP51_EXACT_HEAD_REPLAY_PASS {manifest['manifest_digest']}")
    print(f"staging={destination}")
    return 0


def validate_replay_manifest(path: Path, expected_commit: str) -> dict[str, Any]:
    manifest = load_json(path)
    if manifest.get("source_commit") != expected_commit:
        raise ReplayError("replay manifest source commit does not match current head")
    if manifest.get("specification_digest") != SPECIFICATION_DIGEST:
        raise ReplayError("replay manifest specification digest mismatch")
    expected = payload_digest(manifest, "manifest_digest")
    if manifest.get("manifest_digest") != expected:
        raise ReplayError("replay manifest digest mismatch")
    if manifest.get("working_tree_clean_after_replay") is not True:
        raise ReplayError("replay manifest did not finish from clean Git state")
    return manifest


def promote_replay() -> int:
    commit, _ = require_clean_head()
    source_manifest = replay_manifest_path(commit)
    manifest = validate_replay_manifest(source_manifest, commit)
    source = staging_directory(commit)
    TRACKED_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    for record in manifest.get("artifacts", []):
        name = str(record.get("name", ""))
        if name not in ARTIFACT_NAMES:
            raise ReplayError(f"unexpected artifact in replay manifest: {name}")
        staged_path = source / name
        validated = validate_artifact(staged_path, commit)
        if validated["file_sha256"] != record.get("file_sha256"):
            raise ReplayError(f"staged artifact hash drift: {name}")
        shutil.copy2(staged_path, TRACKED_ARTIFACT_ROOT / name)

    promoted: dict[str, Any] = {
        **manifest,
        "promotion_source": str(source_manifest.relative_to(FRONTIER_ROOT)),
        "promoted_artifact_root": "artifacts",
    }
    promoted["manifest_digest"] = payload_digest(promoted, "manifest_digest")
    tracked_record = REPLAY_ROOT / "EXACT_HEAD_REPLAY.json"
    tracked_record.parent.mkdir(parents=True, exist_ok=True)
    tracked_record.write_bytes(
        json.dumps(promoted, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )
    print(f"EXP51_EXACT_HEAD_PROMOTION_PASS {promoted['manifest_digest']}")
    print(f"record={tracked_record}")
    return 0


def check_promoted() -> int:
    commit = git("rev-parse", "HEAD")
    record_path = REPLAY_ROOT / "EXACT_HEAD_REPLAY.json"
    record = load_json(record_path)
    expected = payload_digest(record, "manifest_digest")
    if record.get("manifest_digest") != expected:
        raise ReplayError("tracked replay record digest mismatch")
    source_commit = str(record.get("source_commit", ""))
    if not source_commit or not git("cat-file", "-e", f"{source_commit}^{{commit}}") == "":
        raise ReplayError("tracked replay record source commit is unavailable")
    for artifact in record.get("artifacts", []):
        name = str(artifact.get("name", ""))
        validated = validate_artifact(TRACKED_ARTIFACT_ROOT / name, source_commit)
        if validated["file_sha256"] != artifact.get("file_sha256"):
            raise ReplayError(f"promoted artifact hash mismatch: {name}")
    print(
        f"EXP51_EXACT_HEAD_REPLAY_CURRENT source={source_commit} "
        f"record={record.get('manifest_digest')} current_head={commit}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "promote", "check"), nargs="?", default="run")
    args = parser.parse_args()
    try:
        if args.mode == "run":
            return run_replay()
        if args.mode == "promote":
            return promote_replay()
        return check_promoted()
    except ReplayError as exc:
        print(f"EXP51_EXACT_HEAD_REPLAY_FAIL\n- {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
