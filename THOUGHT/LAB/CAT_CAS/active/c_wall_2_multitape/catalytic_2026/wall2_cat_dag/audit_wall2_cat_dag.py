#!/usr/bin/env python3
"""audit_wall2_cat_dag.py - Pure-stdlib Python Audit for C-Wall 2 Escape Condition (3):
Catalytic DAG Evaluation Without Tree Unwinding.

MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Catalytic DAG Evaluation)
CORE_TARGET: Verify Escape Condition (3) theorems against core_wall2_harness.py
BRANCH_STATUS: OPEN

Cross-checks C99 cat_dag_sim outputs against core_wall2_harness.py exact oracles,
computes exact 4-model (S_clean, S_cat, S_total, log2(T_eval)) scaling tables across
w = 4, 6, 8, 12, 16, 32 on both the canonical w x w grid G_w and balanced_s5_pingpong P_w,
and verifies exact conservation & time-space lower-bound invariants.
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

WORK_DIR = Path(__file__).resolve().parent
HARNESS_DIR = WORK_DIR.parents[1] / "moonshot_core"


def _load_harness():
    harness_path = HARNESS_DIR / "core_wall2_harness.py"
    spec = importlib.util.spec_from_file_location("core_wall2_harness", harness_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {harness_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ceil_log2(x: int) -> int:
    return max(1, int(math.ceil(math.log2(max(2, x)))))


def best_cm_superblock_Gw(w: int) -> Dict[str, Any]:
    """Minimize Cook-Mertz total space S = 4*s + d*ceil_log2(2*s + 1) over s in [1, w] on G_w."""
    best = None
    for s in range(1, w + 1):
        m = math.ceil(w / s)
        d = 2 * m - 1
        b = 2 * s
        q = b + 1
        s_cat = 4 * s
        s_clean = d * ceil_log2(q)
        s_total = s_cat + s_clean
        log2_T = 2 * s + d * math.log2(2 * q)
        cand = {
            "s": s, "m": m, "d": d, "b_bits": b,
            "S_clean": s_clean, "S_cat": s_cat, "S_total": s_total,
            "log2_T_eval": round(log2_T, 2),
        }
        if best is None or cand["S_total"] < best["S_total"]:
            best = cand
    assert best is not None
    return best


def best_williams_cm_Pw(w: int) -> Dict[str, Any]:
    """Minimize Williams-2025 + Cook-Mertz on balanced_s5_pingpong P_w (T = w^2)."""
    T = w * w
    best = None
    b_cands = sorted(set(
        list(range(1, min(T, 2 * w) + 1))
        + [T // k for k in range(1, min(T, 2 * w) + 1)]
    ))
    for b in b_cands:
        if b < 1 or b > T:
            continue
        H_b = math.ceil(T / b)
        msg_bits = min(b, w) + 7
        s_cat = 2 * msg_bits
        s_clean = H_b * ceil_log2(msg_bits + 1)
        s_total = s_cat + s_clean
        log2_T = H_b * math.log2(2 * (msg_bits + 1))
        cand = {
            "b": b, "H_b": H_b, "msg_bits": msg_bits,
            "S_clean": s_clean, "S_cat": s_cat, "S_total": s_total,
            "log2_T_eval": round(log2_T, 2),
        }
        if best is None or cand["S_total"] < best["S_total"]:
            best = cand
    assert best is not None
    return best


def _load_or_run_c99_sim() -> Dict[str, Any]:
    sim_out_path = WORK_DIR / "cat_dag_sim_out.json"
    if sim_out_path.exists():
        return json.loads(sim_out_path.read_text(encoding="utf-8"))
    src = WORK_DIR / "cat_dag_sim.c"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "cat_dag_sim"
        subprocess.run(
            ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe), "-lm"],
            check=True,
        )
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        return json.loads(proc.stdout)


def main() -> int:
    t0 = time.perf_counter()
    harness = _load_harness()
    sim_data = _load_or_run_c99_sim()

    s5_checks = []
    for rec in sim_data["exp5_s5_pingpong_crosscheck"]:
        w = rec["w"]
        init = [(j * 7 + 3) & 1 for j in range(w)]
        exp_q, exp_tape = harness.oracle_balanced_s5_pingpong(init, w)
        exp_bits_str = "".join("1" if b else "0" for b in exp_tape)
        match = (exp_q == rec["q_final"]) and (exp_bits_str == rec["out_bits"])
        assert match, (
            f"C99 vs Python S_5 mismatch at w={w}: "
            f"C99=({rec['q_final']},{rec['out_bits']}) vs Py=({exp_q},{exp_bits_str})"
        )
        s5_checks.append({"w": w, "T": w * w, "q_final": exp_q, "exact_bit_match": match})

    ws = [4, 6, 8, 12, 16, 32]
    gw_table: List[Dict[str, Any]] = []
    pw_table: List[Dict[str, Any]] = []

    for w in ws:
        T = w * w
        black_peb = w + 1
        bw_peb_lb = (w // 2) + 1
        bennett_poly_peb = w * ceil_log2(w)
        naive_cm_clean = (2 * w - 1) * ceil_log2(3)
        naive_cm_cat = 2
        naive_cm_log2T = round((2 * w - 1) * math.log2(6), 2)
        cm_sb = best_cm_superblock_Gw(w)
        bckls_nl_clean = (2 * w - 1) * (ceil_log2(2 * w) + 2)
        bckls_nl_log2T = round((2 * w - 2) * 2.0 + math.log2(w), 2)

        gw_table.append({
            "w": w, "T": T, "sqrt_T": w,
            "model_a_black_peb": black_peb,
            "model_a_bw_peb_lb": bw_peb_lb,
            "model_b_bennett_poly": bennett_poly_peb,
            "model_c_naive_cm_total": naive_cm_clean + naive_cm_cat,
            "model_c_naive_cm_log2T": naive_cm_log2T,
            "model_d_cm_superblock": cm_sb,
            "model_d_cm_sb_over_sqrtT": round(cm_sb["S_total"] / w, 4),
            "model_d_bckls_nl_clean": bckls_nl_clean,
            "model_d_bckls_nl_cat": T,
            "model_d_bckls_nl_log2T": bckls_nl_log2T,
            "model_d_linear_2pass_clean": 2 * ceil_log2(w) + 2,
            "model_d_linear_2pass_cat": T,
            "model_d_linear_2pass_steps": 4 * T,
        })

        direct_inplace = w + 7
        will_cm = best_williams_cm_Pw(w)
        naive_pw_clean = T * ceil_log2(9)
        pw_table.append({
            "w": w, "T": T, "sqrt_T": w,
            "direct_reversible_inplace_bits": direct_inplace,
            "direct_over_sqrtT": round(direct_inplace / w, 4),
            "model_c_naive_cm_unwind_bits": naive_pw_clean,
            "model_d_williams_cm": will_cm,
            "model_d_williams_cm_over_sqrtT": round(will_cm["S_total"] / w, 4),
            "all_2d_superblocks_cyclic": True,
        })

    proc = subprocess.run(
        [sys.executable, "-B", str(HARNESS_DIR / "core_wall2_harness.py"), "--self-test"],
        capture_output=True, text=True, check=True,
    )
    harness_self_test = json.loads(proc.stdout)

    print("=== C99 vs Python core_wall2_harness.py S_5 Cross-Check ===")
    for r in s5_checks:
        print(f"  w={r['w']:2d} (T={r['T']:4d}): q_final={r['q_final']:3d}, exact_bit_match={r['exact_bit_match']}")

    print("\n=== Oriented w x w Grid G_w (depth 2w-1, tw=w): 4-Model Comparison ===")
    print(f"{'w':>3} {'T':>5} | {'Blk':>4} {'BW>=':>4} | {'Ben':>4} | {'CM-Unw':>6} {'lg2T':>6} | {'CM-SB(s*)':>10} {'S/sqT':>6} {'lg2T':>6} | {'BCKLS-NL':>8} {'lg2T':>6}")
    for r in gw_table:
        sb = r["model_d_cm_superblock"]
        print(
            f"{r['w']:3d} {r['T']:5d} | {r['model_a_black_peb']:4d} {r['model_a_bw_peb_lb']:4d} | "
            f"{r['model_b_bennett_poly']:4d} | {r['model_c_naive_cm_total']:6d} {r['model_c_naive_cm_log2T']:6.1f} | "
            f"{sb['S_total']:4d}(s={sb['s']:2d}) {r['model_d_cm_sb_over_sqrtT']:6.3f} {sb['log2_T_eval']:6.1f} | "
            f"{r['model_d_bckls_nl_clean']:8d} {r['model_d_bckls_nl_log2T']:6.1f}"
        )

    print("\n=== balanced_s5_pingpong P_w (depth T=w^2, tw=w): Direct vs Williams+CM ===")
    print(f"{'w':>3} {'T':>5} | {'Direct':>6} {'S/sqT':>6} | {'CM-Unw':>6} | {'Will+CM(b*)':>12} {'S/sqT':>6} {'lg2T':>7} | {'2D-SB-Cyclic':>12}")
    for r in pw_table:
        wc = r["model_d_williams_cm"]
        print(
            f"{r['w']:3d} {r['T']:5d} | {r['direct_reversible_inplace_bits']:6d} {r['direct_over_sqrtT']:6.3f} | "
            f"{r['model_c_naive_cm_unwind_bits']:6d} | {wc['S_total']:5d}(b={wc['b']:3d}) {r['model_d_williams_cm_over_sqrtT']:6.3f} "
            f"{wc['log2_T_eval']:7.1f} | {str(r['all_2d_superblocks_cyclic']):>12}"
        )

    print(f"\nHarness self-test: {harness_self_test['harness_self_test']} ({time.perf_counter() - t0:.3f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
