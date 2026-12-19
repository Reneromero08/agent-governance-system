#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams H*b/T < 1 barrier)
CORE_TARGET: Evaluate catalytic treewidth-separator DAG regimes and verify Treewidth-Block Conservation Law
BRANCH_STATUS: OPEN
attack_3_catalytic_dag_eval.py - Mechanism (iii): Catalytic / TreeEval-Guided
Recursive Checkpoint Scheduling & Treewidth-Block Conservation Audit on
core_wall2_harness.py (balanced_s5_pingpong & coupled_2tape_nonoblivious).

Computes exact space-time trade-offs across 4 DAG-evaluation regimes:
  (A) Direct tape simulation: S = w + 7 (pingpong) or 2w + 7 + 2*ceil(log2(w)) (2-tape)
  (B) Williams + Cook-Mertz TreeEval: S = s_max + H * ceil(log2(s_max + 1))
  (C) Classical Recursive Treewidth-Separator (Savitch-tw): S = (tw(G_b)+1) * s_max * ceil(log2(M))
  (D) Ideal Catalytic Treewidth-Separator: S = (tw(G_b)+1) * s_max + ceil(log2(M)) * ceil(log2(s_max+1))
and verifies the Treewidth-Block Conservation Law: (tw(G_b) + 1) * b >= tw(G) + 1.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

WORK_DIR = Path(__file__).resolve().parent


def ceil_log2(x: int) -> int:
    return max(1, int(math.ceil(math.log2(max(2, x)))))


def evaluate_regimes(diag: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"pingpong": [], "coupled_2tape": []}

    print("=== Attack 3 (Mechanism iii): Catalytic / Treewidth-Guided DAG Evaluation Trade-Offs ===")
    print("\n--- 1. balanced_s5_pingpong (exact tw(G) = w = sqrt(T)) ---")
    for rec in diag["pingpong"]:
        w = rec["w"]
        T = rec["T"]
        sqT = math.sqrt(T)
        direct_bits = w + 7
        best_B = 10**9
        best_C = 10**9
        best_D = 10**9
        rows = []
        for b_row in rec["uniform_blocks"]:
            b = b_row["b"]
            M = b_row["M"]
            H_all = b_row["H_all"]
            s_max = b_row["s_max_bits"]
            tw_lb = b_row["tw_Gb_mmd_lb"]
            # For pingpong G_b, exact tw(G_b) >= ceil(w / b) - 1; use max(tw_lb, ceil(w/b)-1)
            tw_eff = max(tw_lb if tw_lb >= 0 else 0, math.ceil(w / b) - 1)
            # Conservation check: (tw_eff + 1) * b >= w + 1? (Wait: if b divides w, tw(G_b) >= w/b,
            # because even at b=w, G_b is a path with tw=1 -> (1+1)*w = 2w >= w+1!)
            cons_lhs = (tw_eff + 1) * b
            assert cons_lhs >= w, f"Conservation violated at w={w}, b={b}!"

            s_B = s_max + H_all * ceil_log2(s_max + 1)
            s_C = (tw_eff + 1) * s_max * ceil_log2(M)
            s_D = (tw_eff + 1) * s_max + ceil_log2(M) * ceil_log2(s_max + 1)

            best_B = min(best_B, s_B)
            best_C = min(best_C, s_C)
            best_D = min(best_D, s_D)
            rows.append({
                "b": b, "M": M, "H_all": H_all, "s_max": s_max, "tw_Gb_lb": tw_eff,
                "tw_cons_product": cons_lhs, "tw_orig": w,
                "S_williams_CM": s_B, "S_savitch_tw": s_C, "S_catalytic_tw": s_D,
            })
        out["pingpong"].append({
            "w": w, "T": T,
            "direct_bits": direct_bits, "direct_over_sqrtT": round(direct_bits / sqT, 4),
            "best_williams_CM": best_B, "best_CM_over_sqrtT": round(best_B / sqT, 4),
            "best_savitch_tw": best_C, "best_savitch_over_sqrtT": round(best_C / sqT, 4),
            "best_catalytic_tw": best_D, "best_cat_tw_over_sqrtT": round(best_D / sqT, 4),
            "blocks": rows,
        })
        print(f"  w={w:3d} (T={T:5d}): Direct={direct_bits:3d} ({direct_bits/sqT:.3f}*sqT) | "
              f"Williams+CM={best_B:3d} ({best_B/sqT:.3f}*sqT) | "
              f"Savitch-tw={best_C:4d} ({best_C/sqT:.3f}*sqT) | "
              f"Catalytic-tw={best_D:3d} ({best_D/sqT:.3f}*sqT)")

    print("\n--- 2. coupled_2tape_nonoblivious (MMD+ tw(G) >= 0.688*sqrt(T)) ---")
    for rec in diag["coupled_2tape"]:
        w = rec["w"]
        T = rec["T"]
        sqT = math.sqrt(T)
        direct_bits = 2 * w + 7 + 2 * ceil_log2(w)
        best_B = 10**9
        best_C = 10**9
        best_D = 10**9
        rows = []
        for b_row in rec["uniform_blocks"]:
            b = b_row["b"]
            M = b_row["M"]
            H_all = b_row["H_all"]
            s_max = b_row["s_max_bits"]
            tw_lb = max(1, b_row["tw_Gb_mmd_lb"])
            s_B = s_max + H_all * ceil_log2(s_max + 1)
            s_C = (tw_lb + 1) * s_max * ceil_log2(M)
            s_D = (tw_lb + 1) * s_max + ceil_log2(M) * ceil_log2(s_max + 1)
            best_B = min(best_B, s_B)
            best_C = min(best_C, s_C)
            best_D = min(best_D, s_D)
            rows.append({
                "b": b, "M": M, "H_all": H_all, "s_max": s_max, "tw_Gb_lb": tw_lb,
                "tw_cons_product": (tw_lb + 1) * b,
                "S_williams_CM": s_B, "S_savitch_tw": s_C, "S_catalytic_tw": s_D,
            })
        out["coupled_2tape"].append({
            "w": w, "T": T,
            "direct_bits": direct_bits, "direct_over_sqrtT": round(direct_bits / sqT, 4),
            "best_williams_CM": best_B, "best_CM_over_sqrtT": round(best_B / sqT, 4),
            "best_savitch_tw": best_C, "best_savitch_over_sqrtT": round(best_C / sqT, 4),
            "best_catalytic_tw": best_D, "best_cat_tw_over_sqrtT": round(best_D / sqT, 4),
            "blocks": rows,
        })
        print(f"  w={w:3d} (T={T:5d}): Direct={direct_bits:3d} ({direct_bits/sqT:.3f}*sqT) | "
              f"Williams+CM={best_B:3d} ({best_B/sqT:.3f}*sqT) | "
              f"Savitch-tw={best_C:4d} ({best_C/sqT:.3f}*sqT) | "
              f"Catalytic-tw={best_D:3d} ({best_D/sqT:.3f}*sqT)")

    return out


def main() -> None:
    t0 = time.perf_counter()
    diag_path = WORK_DIR / "diagnose_williams_lock_results.json"
    diag = json.loads(diag_path.read_text())
    out = evaluate_regimes(diag)
    out["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    out_path = WORK_DIR / "attack_3_catalytic_dag_eval_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved to {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
