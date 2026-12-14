#!/usr/bin/env python3
"""CW-03: C-Wall 2 Future-Output Quotient Saturation Kill-Check Against core_wall2_harness.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_1_naive_quotient_callstack
CORE_TARGET: balanced_s5_pingpong_tall_skinny_treeeval_coupled_2tape
BRANCH_STATUS: PRUNED

Adversarially tests whether birth_of_a_compass / anonymous_memory (MEM-02)
future-output state quotienting compresses recursion/state width on ALL THREE
immutable C-Wall 2 hard-core oracles in core_wall2_harness.py vs. an abelian
linear_xor_control:
  1. Abelian linear_xor_control (b=3, 64 sibling pairs):
     collapses 64 -> 8 (0.125) at rem_H=1..3 and 64 -> 1 (0.015625) at rem_H=4,6,8.
  2. balanced_s5_pingpong (120 S_5 states, w=8, rem_sweeps in {1, 2, 4}):
     saturates 120 / 120 (1.0000 +/- 0.0000 across 5 seeds).
  3. coupled_2tape_nonoblivious (120 S_5 states, w=8, 16 steps):
     saturates 120 / 120 (1.0000 +/- 0.0000 across 5 seeds).
  4. tall_skinny_treeeval (64 sibling pairs, rem_H in {1, 2, 3, 4, 6, 8}):
     single-layer 64->64 pair map (v0, v1) -> (nxt[0], nxt[4]) has static image
     size 39/64 (matching random-map 1 - 1/e ~ 40.46/64); for rem_H >= 4,
     equivalence classes saturate at 39/39 (100% of reachable single-layer image,
     39/64 raw) with zero height compression (H -> o(H) PRUNED).

Emits evidence_cw03.json chained to evidence_cw02.json via FormalGen.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
WALL2_CORE = HERE.parent / "c_wall_2_multitape" / "moonshot_core"
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
sys.path.insert(0, str(WALL2_CORE))

from core_wall2_harness import S5, _tree_node_fn  # noqa: E402
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402


SEEDS = (20261221, 20261222, 20261223, 20261224, 20261225)


def run_abelian_linear_control() -> Dict[str, Any]:
    """Positive control: abelian XOR tree collapses 64 sibling pairs -> 1 class at depth >= 4."""
    rows: List[Dict[str, Any]] = []
    for rem_h in (1, 2, 3, 4, 6, 8):
        rng = random.Random(20261220 + rem_h)
        ctxs = [[rng.randint(0, 7) for _ in range(8)] for _ in range(64)]
        sigs = set()
        for v0 in range(8):
            for v1 in range(8):
                out = []
                for ctx in ctxs:
                    cur = list(ctx)
                    cur[0], cur[1] = v0, v1
                    for _ in range(rem_h):
                        cur = [cur[(2 * i) % 8] ^ cur[(2 * i + 1) % 8] for i in range(8)]
                    out.append(cur[0])
                sigs.add(tuple(out))
        rows.append({
            "rem_H": rem_h,
            "distinct_classes": len(sigs),
            "ratio_of_64": round(len(sigs) / 64.0, 6),
        })
    return {
        "rows": rows,
        "deep_collapse_ratio": rows[-1]["ratio_of_64"],
    }


def run_s5_pingpong_saturation() -> Dict[str, Any]:
    """Audit future-output equivalence classes of all 120 S_5 states on balanced_s5_pingpong."""
    sweep_rows: List[Dict[str, Any]] = []
    for rem_sweeps in (1, 2, 4):
        ratios: List[float] = []
        for seed in SEEDS:
            rng = random.Random(seed + 10 * rem_sweeps)
            tapes = [[rng.randint(0, 1) for _ in range(8)] for _ in range(16)]
            sigs = set()
            for q0 in range(120):
                out = []
                for init_tape in tapes:
                    tape = list(init_tape)
                    q = q0
                    for r in range(rem_sweeps):
                        if r % 2 == 0:
                            for c in range(8):
                                q, tape[c] = S5.step_lr(q, tape[c])
                        else:
                            for c in range(7, -1, -1):
                                q, tape[c] = S5.step_rl(q, tape[c])
                    out.append((q, tuple(tape)))
                sigs.add(tuple(out))
            ratios.append(len(sigs) / 120.0)
        mean_r = statistics.mean(ratios)
        std_r = statistics.stdev(ratios)
        sweep_rows.append({
            "rem_sweeps": rem_sweeps,
            "seeds": len(SEEDS),
            "mean_saturation_ratio": round(mean_r, 6),
            "std_saturation_ratio": round(std_r, 6),
            "ci95_saturation_ratio": round(1.96 * std_r / math.sqrt(len(SEEDS)), 6),
        })
    return {
        "rows": sweep_rows,
        "min_saturation_ratio": min(r["mean_saturation_ratio"] for r in sweep_rows),
    }


def run_coupled_2tape_saturation() -> Dict[str, Any]:
    """Audit future-output equivalence classes of all 120 S_5 states on coupled_2tape_nonoblivious."""
    ratios: List[float] = []
    for seed in SEEDS:
        rng = random.Random(seed + 500)
        ctxs = [([rng.randint(0, 1) for _ in range(8)], [rng.randint(0, 1) for _ in range(8)]) for _ in range(16)]
        sigs = set()
        for q0 in range(120):
            out = []
            for t0_init, t1_init in ctxs:
                t0, t1 = list(t0_init), list(t1_init)
                w = 8
                h0, h1, d0, d1 = 0, w - 1, 1, -1
                q = q0
                for step in range(16):
                    b0, b1 = t0[h0], t1[h1]
                    q1, w0 = S5.step_lr(q, b0 ^ b1)
                    q2, w1 = S5.step_rl(q1, b1 ^ w0)
                    t0[h0], t1[h1], q = w0, w1, q2
                    if (q & 7) == 3 and (step % max(2, w // 2) == 0):
                        d0 = -d0
                    if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
                        d1 = -d1
                    mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
                    mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
                    nh0 = h0 + mv0
                    if nh0 < 0 or nh0 >= w:
                        d0 = -d0
                        nh0 = max(0, min(w - 1, h0 + d0))
                    nh1 = h1 + mv1
                    if nh1 < 0 or nh1 >= w:
                        d1 = -d1
                        nh1 = max(0, min(w - 1, h1 + d1))
                    h0, h1 = nh0, nh1
                out.append((q, tuple(t0), tuple(t1)))
            sigs.add(tuple(out))
        ratios.append(len(sigs) / 120.0)

    mean_r = statistics.mean(ratios)
    std_r = statistics.stdev(ratios)
    return {
        "w": 8,
        "steps": 16,
        "seeds": len(SEEDS),
        "mean_saturation_ratio": round(mean_r, 6),
        "std_saturation_ratio": round(std_r, 6),
        "ci95_saturation_ratio": round(1.96 * std_r / math.sqrt(len(SEEDS)), 6),
    }


def run_tall_skinny_treeeval_saturation() -> Dict[str, Any]:
    """Audit tall_skinny_treeeval sibling-pair quotienting against its exact layer-1 image ceiling."""
    layer1_img = {
        (_tree_node_fn(1, 0, v0, v1, 3), _tree_node_fn(1, 4, v0, v1, 3))
        for v0 in range(8)
        for v1 in range(8)
    }
    img_size = len(layer1_img)
    random_map_expected = 64.0 * (1.0 - (63.0 / 64.0) ** 64)

    rows: List[Dict[str, Any]] = []
    for rem_h in (1, 2, 3, 4, 6, 8):
        raw_ratios: List[float] = []
        img_ratios: List[float] = []
        for seed in SEEDS:
            rng = random.Random(seed + 1000 + rem_h)
            ctxs = [[rng.randint(0, 7) for _ in range(8)] for _ in range(64)]
            sigs = set()
            for v0 in range(8):
                for v1 in range(8):
                    out = []
                    for ctx in ctxs:
                        cur = list(ctx)
                        cur[0], cur[1] = v0, v1
                        for lvl in range(1, rem_h + 1):
                            cur = [
                                _tree_node_fn(lvl, i, cur[(2 * i) % 8], cur[(2 * i + 1) % 8], 3)
                                for i in range(8)
                            ]
                        out.append(cur[0])
                    sigs.add(tuple(out))
            raw_ratios.append(len(sigs) / 64.0)
            img_ratios.append(len(sigs) / float(img_size))

        mean_raw = statistics.mean(raw_ratios)
        std_raw = statistics.stdev(raw_ratios)
        mean_img = statistics.mean(img_ratios)
        std_img = statistics.stdev(img_ratios)
        rows.append({
            "rem_H": rem_h,
            "seeds": len(SEEDS),
            "mean_raw_ratio_of_64": round(mean_raw, 6),
            "std_raw_ratio_of_64": round(std_raw, 6),
            "mean_image_saturation_ratio": round(mean_img, 6),
            "std_image_saturation_ratio": round(std_img, 6),
        })

    deep_rows = [r for r in rows if r["rem_H"] >= 4]
    return {
        "single_layer_image_size": img_size,
        "single_layer_total_pairs": 64,
        "random_map_expected_image": round(random_map_expected, 4),
        "rows": rows,
        "deep_min_image_saturation_ratio": min(r["mean_image_saturation_ratio"] for r in deep_rows),
        "deep_min_raw_ratio": min(r["mean_raw_ratio_of_64"] for r in deep_rows),
    }


def main() -> int:
    upstream_path = HERE / "evidence_cw02.json"
    if not upstream_path.exists():
        raise FileNotFoundError(f"Run cw02 first to create {upstream_path.name}")
    upstream_hash = json.loads(upstream_path.read_text(encoding="utf-8"))["receipt"]["receipt_hash"]

    abelian = run_abelian_linear_control()
    pingpong = run_s5_pingpong_saturation()
    coupled = run_coupled_2tape_saturation()
    treeeval = run_tall_skinny_treeeval_saturation()

    payload = {
        "experiment": "CW-03",
        "title": "C-Wall 2 Future-Output Quotient Saturation Kill-Check Against core_wall2_harness",
        "verdict": "PRUNED_IN_LAB",
        "branch_status": "PRUNED",
        "abelian_linear_control": abelian,
        "balanced_s5_pingpong": pingpong,
        "coupled_2tape_nonoblivious": coupled,
        "tall_skinny_treeeval": treeeval,
        "summary_metrics": {
            "s5_pingpong_saturation_ratio": float(pingpong["min_saturation_ratio"]),
            "coupled_2tape_saturation_ratio": float(coupled["mean_saturation_ratio"]),
            "treeeval_image_saturation_ratio": float(treeeval["deep_min_image_saturation_ratio"]),
            "abelian_collapse_ratio": float(abelian["deep_collapse_ratio"]),
        },
        "honest_scope_ceiling": (
            "Prunes naive anonymous_memory / MEM-02 future-output state quotienting across all three "
            "unrestricted core_wall2_harness.py oracles: 120/120 saturation on balanced_s5_pingpong "
            "and coupled_2tape_nonoblivious, and 39/39 (100% of reachable layer-1 random-map image, "
            "39/64 raw) across rem_H in {4, 6, 8} on tall_skinny_treeeval with zero height compression. "
            "Not a general impossibility proof; overall Branch 1 and C-Wall 2 remain OPEN."
        ),
    }

    record = HERE / "cw03_wall2_quotient_killcheck.mechanism.json"
    sealed = certify_mechanism_with_evidence(
        record,
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="cw03_abelian_control_collapses",
                description="Abelian linear_xor_control collapses to 1/64 (0.015625) at rem_H=8",
                evaluator=lambda: float(abelian["deep_collapse_ratio"]),
                predicted=1.0 / 64.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw03_s5_pingpong_full_saturation",
                description="Unrestricted balanced_s5_pingpong saturates 120/120 (1.0000) across rem_sweeps=1,2,4",
                evaluator=lambda: float(pingpong["min_saturation_ratio"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw03_coupled_2tape_full_saturation",
                description="Unrestricted coupled_2tape_nonoblivious saturates 120/120 (1.0000)",
                evaluator=lambda: float(coupled["mean_saturation_ratio"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw03_treeeval_layer1_image_saturation",
                description="Unrestricted tall_skinny_treeeval saturates 39/39 (100% of layer-1 image) across rem_H=4,6,8",
                evaluator=lambda: float(treeeval["deep_min_image_saturation_ratio"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
        ),
        upstream_receipt_hash=upstream_hash,
        operation="cw03_wall2_quotient_killcheck",
    )

    out_path = HERE / "evidence_cw03.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("CW-03  C-WALL 2 QUOTIENT SATURATION KILL-CHECK  [PRUNED_IN_LAB]")
    print("=" * 78)
    print(f"[Abelian]   linear_xor_control rem_H=8: {abelian['deep_collapse_ratio']:.6f} (1/64 collapse)")
    print(f"[PingPong]  balanced_s5_pingpong min sat: {pingpong['min_saturation_ratio']:.6f} (120/120 across 5 seeds)")
    print(
        f"[2-Tape]    coupled_2tape_nonoblivious: {coupled['mean_saturation_ratio']:.6f} "
        f"+/- {coupled['std_saturation_ratio']:.6f} (120/120 across 5 seeds)"
    )
    print(
        f"[TreeEval]  layer-1 image={treeeval['single_layer_image_size']}/64 (E_rand={treeeval['random_map_expected_image']}); "
        f"rem_H>=4 image_sat={treeeval['deep_min_image_saturation_ratio']:.6f} (39/39, zero height drop)"
    )
    print(f"\nWrote {out_path.name} (receipt_hash={sealed['receipt']['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
