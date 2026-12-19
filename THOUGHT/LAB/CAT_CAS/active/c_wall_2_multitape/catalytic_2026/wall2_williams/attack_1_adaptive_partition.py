#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams H*b/T < 1 barrier)
CORE_TARGET: Test adaptive non-uniform block partitioning and exact telescoping lower bound via C99 DP
BRANCH_STATUS: OPEN
attack_1_adaptive_partition.py - Mechanism (i): Adaptive / Non-Uniform Block Partitioning
tested against exact core_wall2_harness.py traces using compiled C99 exact DP solver.

Also runs an executable adaptive-block simulator with bit-exact SHA-256 verification
and negative control (corrupted block summary caught immediately).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import tempfile
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORK_DIR = Path(__file__).resolve().parent
def _load_harness():
    import importlib.util
    hpath = Path(__file__).resolve().parents[2] / "moonshot_core" / "core_wall2_harness.py"
    spec = importlib.util.spec_from_file_location("_cwall2_harness_mod", str(hpath))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load {hpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

H = _load_harness()

def sha256_state(parts: Tuple[Any, ...]) -> str:
    h = hashlib.sha256()
    h.update(repr(parts).encode("utf-8"))
    return h.hexdigest()[:16]

def trace_pingpong(init_bits: List[int], t_sweeps: int) -> Tuple[List[int], int, Tuple[int, ...]]:
    """Run exact balanced_s5_pingpong and record accessed cell c at every step."""
    w = len(init_bits)
    tape = list(init_bits)
    q = S5.id_elem
    trace: List[int] = []
    for r in range(t_sweeps):
        if r % 2 == 0:
            for c in range(w):
                trace.append(c)
                q, tape[c] = S5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                trace.append(c)
                q, tape[c] = S5.step_rl(q, tape[c])
    # Cross-check bit-exact against immutable oracle
    exp_q, exp_tape = H.oracle_balanced_s5_pingpong(init_bits, t_sweeps)
    assert q == exp_q and tuple(tape) == exp_tape, "Pingpong trace mismatch!"
    return trace, q, tuple(tape)

def trace_coupled_2tape(
    t0_init: List[int], t1_init: List[int], steps: int
) -> Tuple[List[Tuple[int, int]], int, Tuple[int, ...], Tuple[int, ...], int]:
    """Run exact coupled_2tape_nonoblivious and record (h0, h1) at every step."""
    w = len(t0_init)
    t0 = list(t0_init)
    t1 = list(t1_init)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = S5.id_elem
    reversals = 0
    trace: List[Tuple[int, int]] = []
    for step in range(steps):
        trace.append((h0, h1))
        b0, b1 = t0[h0], t1[h1]
        q1, w0 = S5.step_lr(q, b0 ^ b1)
        q2, w1 = S5.step_rl(q1, b1 ^ w0)
        t0[h0] = w0
        t1[h1] = w1
        q = q2
        if (q & 7) == 3 and (step % max(2, w // 2) == 0):
            d0 = -d0
            reversals += 1
        if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
            d1 = -d1
            reversals += 1
        mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
        mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
        nh0 = h0 + mv0
        if nh0 < 0 or nh0 >= w:
            d0 = -d0
            reversals += 1
            nh0 = max(0, min(w - 1, h0 + d0))
        nh1 = h1 + mv1
        if nh1 < 0 or nh1 >= w:
            d1 = -d1
            reversals += 1
            nh1 = max(0, min(w - 1, h1 + d1))
        h0, h1 = nh0, nh1

    exp_q, exp_t0, exp_t1, exp_rev = H.oracle_coupled_2tape_nonoblivious(t0_init, t1_init, steps)
    assert q == exp_q and tuple(t0) == exp_t0 and tuple(t1) == exp_t1 and reversals == exp_rev
    return trace, q, tuple(t0), tuple(t1), reversals


def compile_c99() -> Path:
    src = WORK_DIR / "adaptive_partition_dp.c"
    exe = WORK_DIR / "adaptive_partition_dp"
    cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe), "-lm"]
    subprocess.run(cmd, check=True)
    return exe


def run_c_dp(exe: Path, mode: int, w: int, trace: List[Any]) -> Dict[str, Any]:
    T = len(trace)
    lines = [f"{mode} {w} {T}"]
    if mode == 1:
        lines.extend(str(c) for c in trace)
    else:
        lines.extend(f"{c0} {c1}" for c0, c1 in trace)
    payload = "\n".join(lines) + "\n"
    proc = subprocess.run([str(exe)], input=payload, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def fit_slope(xs: List[float], ys: List[float]) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return round(num / den, 4) if den > 1e-12 else 0.0


def verify_adaptive_simulation_2tape(
    t0_init: List[int], t1_init: List[int], steps: int, K: int, corrupt: bool = False
) -> Tuple[bool, str, str, int]:
    """Execute an actual adaptive block-by-block simulation of coupled_2tape_nonoblivious
    where each block runs until touching K distinct cells, outputs a block summary
    (modified cell dict + exit q, h0, h1, d0, d1), and merges into the next block.
    Verifies bit-exact SHA-256 match against H.oracle_coupled_2tape_nonoblivious.
    """
    w = len(t0_init)
    exp_q, exp_t0, exp_t1, _ = H.oracle_coupled_2tape_nonoblivious(t0_init, t1_init, steps)
    exp_sha = sha256_state((exp_q, exp_t0, exp_t1))

    t0 = list(t0_init)
    t1 = list(t1_init)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = H.S5.id_elem
    step = 0
    n_blocks = 0
    while step < steps:
        touched = set()
        # Local block buffer (only cells touched in this block)
        blk_t0: Dict[int, int] = {}
        blk_t1: Dict[int, int] = {}
        while step < steps:
            c0, c1 = h0, h1
            new_cells = (0 if c0 in touched else 1) + (0 if (w + c1) in touched else 1)
            if len(touched) + new_cells > K:
                break
            touched.add(c0)
            touched.add(w + c1)
            b0 = blk_t0.get(c0, t0[c0])
            b1 = blk_t1.get(c1, t1[c1])
            q1, w0 = H.S5.step_lr(q, b0 ^ b1)
            q2, w1 = H.S5.step_rl(q1, b1 ^ w0)
            blk_t0[c0] = w0
            blk_t1[c1] = w1
            q = q2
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
            step += 1
        # Commit block summary
        for k, v in blk_t0.items():
            t0[k] = v
        for k, v in blk_t1.items():
            t1[k] = v
        if corrupt and n_blocks == 0:
            t0[0] ^= 1
        n_blocks += 1

    got_sha = sha256_state((q, tuple(t0), tuple(t1)))
    return (got_sha == exp_sha), exp_sha, got_sha, n_blocks


def main() -> None:
    t0 = time.perf_counter()
    exe = compile_c99()
    out: Dict[str, Any] = {"pingpong": [], "coupled_2tape": [], "sim_verification": []}

    print("=== Attack 1 (Mechanism i): Exact Optimal Adaptive Non-Uniform Partitioning ===")
    print("\n--- 1. balanced_s5_pingpong ---")
    rng_pp = random.Random(20261207)
    pp_T, pp_bal, pp_cm = [], [], []
    for w in (8, 16, 32, 64, 128):
        init0 = [rng_pp.randint(0, 1) for _ in range(w)]
        _init1 = [rng_pp.randint(0, 1) for _ in range(w)]
        trace, _, _ = trace_pingpong(init0, w)
        res = run_c_dp(exe, 1, w, trace)
        assert res["dp_mismatches"] == 0, f"DP mismatch at w={w}!"
        out["pingpong"].append(res)
        pp_T.append(float(w * w))
        pp_bal.append(float(res["adaptive_best_balanced"]["max_M_s"]))
        pp_cm.append(float(res["adaptive_best_CM"]["cm_bits"]))
        ab = res["adaptive_best_balanced"]
        ub = res["uniform_best_balanced"]
        ac = res["adaptive_best_CM"]
        uc = res["uniform_best_CM"]
        print(f"  w={w:3d} (T={w*w:5d}, DP_chk={res['dp_cross_checks']}): "
              f"Adapt_bal={ab['max_M_s']:3d} ({ab['ratio_sqrtT']:.4f}*sqT) vs Unif_bal={ub['max_M_s']:3d} ({ub['ratio_sqrtT']:.4f}) | "
              f"Adapt_CM={ac['cm_bits']:3d} ({ac['cm_over_sqrtT']:.4f}*sqT) vs Unif_CM={uc['cm_bits']:3d} ({uc['cm_over_sqrtT']:.4f}) | "
              f"H*b_max/T={ac['H_bmax_over_T']:.4f}")
    out["pingpong_scaling"] = {
        "alpha_adaptive_bal_top3": fit_slope(pp_T[-3:], pp_bal[-3:]),
        "alpha_adaptive_cm_top3": fit_slope(pp_T[-3:], pp_cm[-3:]),
    }
    print(f"  -> Pingpong top-3 scaling: alpha_bal={out['pingpong_scaling']['alpha_adaptive_bal_top3']}, "
          f"alpha_CM={out['pingpong_scaling']['alpha_adaptive_cm_top3']}")

    print("\n--- 2. coupled_2tape_nonoblivious ---")
    rng_2t = random.Random(20261209)
    c2_T, c2_bal, c2_cm, c2_ubal, c2_ucm = [], [], [], [], []
    for w in (8, 16, 32, 64):
        t0_0 = [rng_2t.randint(0, 1) for _ in range(w)]
        t1_0 = [rng_2t.randint(0, 1) for _ in range(w)]
        _t0_1 = [rng_2t.randint(0, 1) for _ in range(w)]
        _t1_1 = [rng_2t.randint(0, 1) for _ in range(w)]
        trace, _, _, _, _ = trace_coupled_2tape(t0_0, t1_0, w * w)
        res = run_c_dp(exe, 2, w, trace)
        assert res["dp_mismatches"] == 0, f"DP mismatch at w={w}!"
        out["coupled_2tape"].append(res)
        c2_T.append(float(w * w))
        c2_bal.append(float(res["adaptive_best_balanced"]["max_M_s"]))
        c2_cm.append(float(res["adaptive_best_CM"]["cm_bits"]))
        c2_ubal.append(float(res["uniform_best_balanced"]["max_M_s"]))
        c2_ucm.append(float(res["uniform_best_CM"]["cm_bits"]))
        ab = res["adaptive_best_balanced"]
        ub = res["uniform_best_balanced"]
        ac = res["adaptive_best_CM"]
        uc = res["uniform_best_CM"]
        print(f"  w={w:3d} (T={w*w:5d}, DP_chk={res['dp_cross_checks']}): "
              f"Adapt_bal={ab['max_M_s']:3d} ({ab['ratio_sqrtT']:.4f}*sqT) vs Unif_bal={ub['max_M_s']:3d} ({ub['ratio_sqrtT']:.4f}) | "
              f"Adapt_CM={ac['cm_bits']:3d} ({ac['cm_over_sqrtT']:.4f}*sqT) vs Unif_CM={uc['cm_bits']:3d} ({uc['cm_over_sqrtT']:.4f}) | "
              f"blk_len=[{ac['min_blk_len']},{ac['max_blk_len']}] H*b_max/T={ac['H_bmax_over_T']:.4f}")

        # Executable adaptive simulation verification + negative control
        ok_pos, exp_sha, got_sha, n_blk = verify_adaptive_simulation_2tape(t0_0, t1_0, w * w, ac["K"], corrupt=False)
        ok_neg, _, bad_sha, _ = verify_adaptive_simulation_2tape(t0_0, t1_0, w * w, ac["K"], corrupt=True)
        assert ok_pos and not ok_neg and n_blk == ac["M"], f"Sim verification failed at w={w}!"
        out["sim_verification"].append({
            "w": w, "K": ac["K"], "blocks": n_blk,
            "pos_match": ok_pos, "neg_caught": not ok_neg,
            "exp_sha": exp_sha, "got_sha": got_sha, "corrupt_sha": bad_sha,
        })

    out["coupled_2tape_scaling"] = {
        "alpha_adaptive_bal_top3": fit_slope(c2_T[-3:], c2_bal[-3:]),
        "alpha_uniform_bal_top3": fit_slope(c2_T[-3:], c2_ubal[-3:]),
        "alpha_adaptive_cm_top3": fit_slope(c2_T[-3:], c2_cm[-3:]),
        "alpha_uniform_cm_top3": fit_slope(c2_T[-3:], c2_ucm[-3:]),
    }
    print(f"  -> Coupled 2-tape top-3 scaling: Adapt alpha_bal={out['coupled_2tape_scaling']['alpha_adaptive_bal_top3']} "
          f"(Unif {out['coupled_2tape_scaling']['alpha_uniform_bal_top3']}), "
          f"Adapt alpha_CM={out['coupled_2tape_scaling']['alpha_adaptive_cm_top3']} "
          f"(Unif {out['coupled_2tape_scaling']['alpha_uniform_cm_top3']})")
    print("  -> Executable adaptive simulator SHA-256 verification: 4/4 PASS, 4/4 corrupt controls caught!")

    out["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    out_path = WORK_DIR / "attack_1_adaptive_partition_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved to {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
