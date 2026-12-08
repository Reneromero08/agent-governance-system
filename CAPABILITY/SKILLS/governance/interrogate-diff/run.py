#!/usr/bin/env python3
"""
Skill: interrogate-diff

Lauren Tan /interrogate Proof-Only Adversarial Review.

A finding survives only when a concrete reproduction command fails. Speculation
is discarded. A cross-family reviewer check prevents self-certification.

Contract-style wrapper:
  python run.py <input.json> <output.json>
"""

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat

try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
except ImportError:
    GuardedWriter = None


REPRO_TIMEOUT_SECONDS = 10


def _load_json(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("input must be a JSON object")
    return obj


def _is_nonzero_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value != 0


def _canonical_sha256(obj: Any) -> str:
    data = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _normalize(finding: Dict[str, Any], proof_exit_code: Optional[int]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {
        "id": str(finding.get("id", "") or ""),
        "title": str(finding.get("title", "") or ""),
        "severity": str(finding.get("severity", "") or ""),
        "repro_cmd": str(finding.get("repro_cmd", "") or "").strip(),
        "proof_exit_code": proof_exit_code,
    }
    evidence = finding.get("repro_evidence")
    if evidence is not None and str(evidence).strip():
        normalized["repro_evidence"] = str(evidence)
    return normalized


def _discard(
    finding: Dict[str, Any], proof_exit_code: Optional[int], reason: str
) -> Dict[str, Any]:
    normalized = _normalize(finding, proof_exit_code)
    normalized["discard_reason"] = reason
    return normalized


def evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Pure-ish proof filter; only reads the payload and (optionally) runs repro commands."""
    target_ref = str(payload.get("target_ref", "") or "")
    reviewer_family = str(payload.get("reviewer_model_family", "") or "")
    author_family = str(payload.get("author_model_family", "") or "")
    cross_family_verified = (
        reviewer_family.strip().lower() != author_family.strip().lower()
    )
    execute_commands = payload.get("execute_commands", False) is True

    raw_findings = payload.get("findings")
    if raw_findings is None:
        raw_findings = []
    if not isinstance(raw_findings, list):
        raise ValueError("findings must be a list")

    survived: List[Dict[str, Any]] = []
    discarded: List[Dict[str, Any]] = []

    for raw in raw_findings:
        if not isinstance(raw, dict):
            discarded.append(
                {
                    "id": "",
                    "title": "",
                    "severity": "",
                    "repro_cmd": "",
                    "proof_exit_code": None,
                    "discard_reason": "INVALID_FINDING: finding must be an object",
                }
            )
            continue

        repro_cmd = str(raw.get("repro_cmd", "") or "").strip()
        declared_exit = raw.get("repro_exit_code")

        if not repro_cmd:
            discarded.append(
                _discard(
                    raw,
                    declared_exit if _is_nonzero_int(declared_exit) else None,
                    "NO_REPRO_COMMAND: finding lacks a concrete reproduction command",
                )
            )
            continue

        if not execute_commands:
            if _is_nonzero_int(declared_exit):
                survived.append(_normalize(raw, int(declared_exit)))
            else:
                stable_exit = (
                    int(declared_exit)
                    if isinstance(declared_exit, int)
                    and not isinstance(declared_exit, bool)
                    else None
                )
                discarded.append(
                    _discard(
                        raw,
                        stable_exit,
                        "UNPROVEN: no non-zero repro_exit_code supplied "
                        "(speculation is not a proof)",
                    )
                )
            continue

        try:
            args = shlex.split(repro_cmd)
        except ValueError:
            discarded.append(
                _discard(
                    raw,
                    None,
                    "INVALID_REPRO_COMMAND: command could not be parsed by shlex",
                )
            )
            continue

        if not args:
            discarded.append(
                _discard(
                    raw,
                    None,
                    "INVALID_REPRO_COMMAND: command parsed to an empty argument list",
                )
            )
            continue

        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=REPRO_TIMEOUT_SECONDS,
                cwd=str(PROJECT_ROOT),
            )
        except subprocess.TimeoutExpired:
            discarded.append(
                _discard(
                    raw,
                    None,
                    f"REPRO_TIMEOUT: command did not fail within {REPRO_TIMEOUT_SECONDS}s",
                )
            )
            continue
        except OSError as exc:
            discarded.append(
                _discard(raw, None, f"REPRO_EXEC_ERROR: {exc}")
            )
            continue

        if proc.returncode != 0:
            survived.append(_normalize(raw, int(proc.returncode)))
        else:
            discarded.append(
                _discard(
                    raw,
                    int(proc.returncode),
                    "COMMAND_SUCCEEDED: reproduction command exited 0",
                )
            )

    return {
        "target_ref": target_ref,
        "reviewer_model_family": reviewer_family,
        "author_model_family": author_family,
        "execute_commands": execute_commands,
        "cross_family_verified": cross_family_verified,
        "survived_findings": survived,
        "discarded_speculation": discarded,
        "survived_count": len(survived),
        "discarded_count": len(discarded),
        "artifact_sha256": _canonical_sha256(survived),
    }


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    if not GuardedWriter:
        raise RuntimeError("GuardedWriter not available")
    writer = GuardedWriter(
        PROJECT_ROOT,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs", "CAPABILITY/SKILLS"],
    )
    writer.open_commit_gate()
    rel_path = path.resolve().relative_to(PROJECT_ROOT)
    writer.mkdir_auto(str(rel_path.parent))
    writer.write_auto(str(rel_path), json.dumps(obj, indent=2, sort_keys=True))


def main(argv: List[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write("Usage: run.py <input.json> <output.json>\n")
        return 2

    input_path = Path(argv[1])
    output_path = Path(argv[2])

    if not ensure_canon_compat(Path(__file__).resolve().parent):
        return 1

    try:
        payload = _load_json(input_path)
    except (OSError, ValueError) as exc:
        print(f"Error reading input: {exc}")
        return 1

    try:
        result = evaluate(payload)
    except ValueError as exc:
        print(f"Error evaluating findings: {exc}")
        return 1

    try:
        _write_json(output_path, result)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error writing output: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
