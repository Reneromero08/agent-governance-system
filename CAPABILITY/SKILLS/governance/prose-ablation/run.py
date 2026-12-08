#!/usr/bin/env python3
"""
Skill: prose-ablation

Lauren Tan /no-prose blinded 3-arm prose ablation planner and scorer.

Plan mode builds a deterministic blinded arm schedule and inventories prose
targets read-only. Score mode compares full / domain-only / minimal-root pass
rates under a cross-family judge.

Contract-style wrapper:
  python run.py <input.json> <output.json>
"""

import json
import random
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


ARMS: List[str] = ["arm_full", "arm_domain_only", "arm_minimal_root"]
BLIND_LABELS: List[str] = ["A", "B", "C"]


def _load_json(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("input must be a JSON object")
    return obj


def _round_lift(high: float, low: float) -> float:
    value = round(high - low, 6)
    return 0.0 if value == 0 else value


def _resolve_target(raw: Any) -> Optional[Path]:
    """Resolve a target inside PROJECT_ROOT; return None when it escapes."""
    try:
        candidate = Path(str(raw))
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (PROJECT_ROOT / candidate).resolve()
        resolved.relative_to(PROJECT_ROOT.resolve())
    except (ValueError, OSError):
        return None
    return resolved


def _inventory_entry(raw: Any) -> Dict[str, Any]:
    raw_text = str(raw)
    resolved = _resolve_target(raw_text)
    if resolved is None:
        return {
            "path": raw_text,
            "exists": False,
            "lines": 0,
            "bytes": 0,
            "accessible": False,
        }
    if not resolved.is_file():
        return {
            "path": raw_text,
            "exists": False,
            "lines": 0,
            "bytes": 0,
            "accessible": True,
        }
    try:
        data = resolved.read_bytes()
    except OSError:
        return {
            "path": raw_text,
            "exists": True,
            "lines": 0,
            "bytes": 0,
            "accessible": False,
        }
    text = data.decode("utf-8", errors="replace")
    return {
        "path": raw_text,
        "exists": True,
        "lines": len(text.splitlines()),
        "bytes": len(data),
        "accessible": True,
    }


def _cross_family(payload: Dict[str, Any]) -> bool:
    author = str(payload.get("author_family", "") or "").strip().lower()
    judge = str(payload.get("judge_family", "") or "").strip().lower()
    return author != judge


def _judge_rejections(payload: Dict[str, Any]) -> List[str]:
    if _cross_family(payload):
        return []
    return [
        "CROSS_FAMILY_JUDGE_REQUIRED: author_family and judge_family must differ "
        "for blinded scoring; self-family judgment is invalid."
    ]


def _plan(payload: Dict[str, Any], seed: int, threshold_lift: float) -> Dict[str, Any]:
    shuffled = list(ARMS)
    random.Random(seed).shuffle(shuffled)
    blind_schedule = {
        f"blind_{label}": arm for label, arm in zip(BLIND_LABELS, shuffled)
    }

    raw_targets = payload.get("prose_targets")
    if raw_targets is None:
        raw_targets = []
    if not isinstance(raw_targets, list):
        raise ValueError("prose_targets must be a list of strings")

    seen = set()
    ordered_targets: List[str] = []
    for raw in raw_targets:
        text = str(raw)
        if text in seen:
            continue
        seen.add(text)
        ordered_targets.append(text)

    prose_inventory = [_inventory_entry(raw) for raw in ordered_targets]

    cross = _cross_family(payload)
    rejections = _judge_rejections(payload)
    return {
        "mode": "plan",
        "author_family": str(payload.get("author_family", "") or ""),
        "judge_family": str(payload.get("judge_family", "") or ""),
        "seed": seed,
        "threshold_lift": threshold_lift,
        "cross_family_judge": cross,
        "judge_valid": cross,
        "accepted": len(rejections) == 0,
        "rejection_reasons": rejections,
        "blind_schedule": blind_schedule,
        "prose_inventory": prose_inventory,
    }


def _score(payload: Dict[str, Any], threshold_lift: float) -> Dict[str, Any]:
    raw_scores = payload.get("arm_scores")
    if not isinstance(raw_scores, dict):
        raise ValueError("arm_scores must be an object for score mode")
    missing = [arm for arm in ARMS if arm not in raw_scores]
    if missing:
        raise ValueError(f"arm_scores missing required arms: {', '.join(missing)}")

    values: Dict[str, float] = {}
    for arm in ARMS:
        try:
            value = float(raw_scores[arm])
        except (TypeError, ValueError):
            raise ValueError(f"arm_scores[{arm!r}] must be a number")
        if value < 0.0 or value > 1.0:
            raise ValueError(f"arm_scores[{arm!r}] must be within [0, 1]")
        values[arm] = value

    arm_full = values["arm_full"]
    arm_domain_only = values["arm_domain_only"]
    arm_minimal_root = values["arm_minimal_root"]

    full_vs_minimal_lift = _round_lift(arm_full, arm_minimal_root)
    domain_vs_minimal_lift = _round_lift(arm_domain_only, arm_minimal_root)
    full_vs_domain = arm_full - arm_domain_only

    if (
        full_vs_minimal_lift < threshold_lift
        and domain_vs_minimal_lift < threshold_lift
    ):
        recommendation = "PRUNE_TO_MINIMAL"
    elif (
        domain_vs_minimal_lift >= threshold_lift
        and full_vs_domain < threshold_lift
    ):
        recommendation = "PRUNE_TO_DOMAIN_ONLY"
    else:
        recommendation = "RETAIN_FULL"

    cross = _cross_family(payload)
    rejections = _judge_rejections(payload)
    return {
        "mode": "score",
        "author_family": str(payload.get("author_family", "") or ""),
        "judge_family": str(payload.get("judge_family", "") or ""),
        "threshold_lift": threshold_lift,
        "arm_scores": {arm: values[arm] for arm in ARMS},
        "full_vs_minimal_lift": full_vs_minimal_lift,
        "domain_vs_minimal_lift": domain_vs_minimal_lift,
        "recommendation": recommendation,
        "cross_family_judge": cross,
        "judge_valid": cross,
        "accepted": len(rejections) == 0,
        "rejection_reasons": rejections,
    }


def evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(payload.get("mode", "") or "").strip()
    try:
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise ValueError("seed must be an integer")
    try:
        threshold_lift = float(payload.get("threshold_lift", 0.05))
    except (TypeError, ValueError):
        raise ValueError("threshold_lift must be a number")

    if mode == "plan":
        return _plan(payload, seed, threshold_lift)
    if mode == "score":
        return _score(payload, threshold_lift)
    raise ValueError("mode must be 'plan' or 'score'")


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
        print(f"Error evaluating ablation: {exc}")
        return 1

    try:
        _write_json(output_path, result)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error writing output: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
