#!/usr/bin/env python3
"""
Skill: correct-escalate

Lauren Tan /correct Mistake Escalation Ladder.

Ranks a proposed fix on five deterministic rungs and enforces the
historical-bug proof requirement. Prose documentation is a last resort.

Contract-style wrapper:
  python run.py <input.json> <output.json>
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat

try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
except ImportError:
    GuardedWriter = None


LAYER_RANKS: Dict[str, int] = {
    "architecture": 1,
    "types": 2,
    "diagnostic_lint": 3,
    "behavior_test": 4,
    "prose_last_resort": 5,
}


def _load_json(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("input must be a JSON object")
    return obj


def evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Pure, deterministic ladder evaluation (no I/O)."""
    mistake_id = str(payload.get("mistake_id", "") or "")
    proposed_layer = str(payload.get("proposed_layer", "") or "").strip()
    caught_historical_bug = payload.get("caught_historical_bug")
    guardrail_ref = str(payload.get("guardrail_ref", "") or "")
    obsolete_prose_refs = payload.get("obsolete_prose_refs")

    rejection_reasons: List[str] = []

    ladder_rank = LAYER_RANKS.get(proposed_layer)
    if ladder_rank is None:
        rejection_reasons.append(
            "UNKNOWN_LAYER: proposed_layer must be one of "
            + ", ".join(sorted(LAYER_RANKS))
            + f"; got {proposed_layer!r}"
        )
        ladder_rank = 0

    # Tan Proof Requirement: every guardrail must catch a real historical bug.
    if caught_historical_bug is not True:
        rejection_reasons.append(
            "TAN_PROOF_REQUIREMENT: caught_historical_bug must be true; a fix "
            "that has not caught a real historical bug is unproven."
        )

    # Prose is the last resort and requires an explicit infeasibility proof.
    if proposed_layer == "prose_last_resort":
        reason = payload.get("lower_layers_infeasible_reason")
        reason_text = reason.strip() if isinstance(reason, str) else ""
        if not reason_text:
            rejection_reasons.append(
                "TAN_PROSE_LAST_RESORT: lower_layers_infeasible_reason must be "
                "non-empty when proposing prose_last_resort."
            )

    prune_candidates: List[str] = []
    if obsolete_prose_refs is None:
        prune_candidates = []
    elif isinstance(obsolete_prose_refs, list):
        prune_candidates = sorted(
            {str(ref) for ref in obsolete_prose_refs if str(ref).strip()}
        )
    else:
        rejection_reasons.append(
            "INVALID_INPUT: obsolete_prose_refs must be a list of strings."
        )

    accepted = len(rejection_reasons) == 0
    if not accepted:
        escalation_verdict = "REJECTED"
    elif proposed_layer == "prose_last_resort":
        escalation_verdict = "APPROVED_PROSE_FALLBACK"
    else:
        escalation_verdict = "APPROVED_DETERMINISTIC"

    return {
        "mistake_id": mistake_id,
        "proposed_layer": proposed_layer,
        "guardrail_ref": guardrail_ref,
        "caught_historical_bug": caught_historical_bug is True,
        "ladder_rank": ladder_rank,
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "prune_prose_candidates": prune_candidates,
        "escalation_verdict": escalation_verdict,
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
        print(f"Error evaluating ladder: {exc}")
        return 1

    try:
        _write_json(output_path, result)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error writing output: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
