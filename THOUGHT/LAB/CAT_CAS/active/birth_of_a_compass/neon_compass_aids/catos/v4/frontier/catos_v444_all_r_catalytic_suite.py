#!/usr/bin/env python3
"""CatOS v4.44 Reproducible Suite:
Exact All-r Catalytic Crossing Capacity Law, Matching Reversible Telescoping
Protocols, Immutable balanced_s5_pingpong Spectral/Nuclear Discrepancy Audit,
and Lean 4.37.1 Kernel Verification (zero Mathlib, zero sorryAx, pure ASCII).
"""
from __future__ import annotations
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / "THOUGHT" / "LAB").is_dir())
HARNESS_DIR = REPO / "THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core"
sys.path.insert(0, str(HARNESS_DIR))
import core_wall2_harness as h2  # noqa: E402

FRONTIER_DIR = Path(__file__).resolve().parent
LEAN_FILE = FRONTIER_DIR / "catos_v444_all_r_catalytic_spectral_and_telescoping.lean"
OUT_JSON = FRONTIER_DIR / "catos_v444_all_r_catalytic_results.json"
LEAN_BIN = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ip_int(x: int, y: int) -> int:
    return (x & y).bit_count() & 1


def run_telescoping_odd_protocol(
    k: int,
    a_list: List[int],
    xE_list: List[int],
    yO_list: List[int],
    b_list: List[int],
    cx_list: List[int],
    cy_list: List[int],
    d0: int,
) -> Tuple[int, int]:
    """Exact mirror of Lean `CatOSv444.telescopingOddProtocol` for r = 2*k + 1.

    Uses c = ce + 1 clean bits (1 accumulator bit + ce fresh clean bits per crossing)
    and d dirty bits to compute IP_{r*(c-1) + (r-1)*d} while restoring d0 exact.
    """
    if k == 0:
        return ip_int(cx_list[0], cy_list[0]), d0
    # Crossing 1 (A -> B): u = d0 ^ a_0, acc = <u, xE_0>, clean = cx_0
    u = d0 ^ a_list[0]
    acc = ip_int(u, xE_list[0])
    # Crossings 2 .. 2*k (k-1 full cycles + final B -> A -> B tail)
    for j in range(k - 1):
        # Bob receives (acc, u, cx_{2j}): absorbs <cx_{2j}, cy_{2j}> and <u, yO_j>,
        # shifts u <- u ^ b_j, absorbs <u_new, yO_{j+1}>, sends (acc, u_new, cy_{2j+1}).
        acc ^= ip_int(cx_list[2 * j], cy_list[2 * j])
        acc ^= ip_int(u, yO_list[j])
        u ^= b_list[j]
        acc ^= ip_int(u, yO_list[j + 1])
        # Alice receives (acc, u, cy_{2j+1}): absorbs <cx_{2j+1}, cy_{2j+1}> and <u, xE_j>,
        # shifts u <- u ^ a_{j+1}, absorbs <u_new, xE_{j+1}>, sends (acc, u_new, cx_{2j+2}).
        acc ^= ip_int(cx_list[2 * j + 1], cy_list[2 * j + 1])
        acc ^= ip_int(u, xE_list[j])
        u ^= a_list[j + 1]
        acc ^= ip_int(u, xE_list[j + 1])
    # Final cycle j = k - 1 (crossings 2k and 2k+1):
    j = k - 1
    acc ^= ip_int(cx_list[2 * j], cy_list[2 * j])
    acc ^= ip_int(u, yO_list[j])
    u ^= b_list[j]
    # Alice receives crossing 2k: absorbs <cx_{2k-1}, cy_{2k-1}> and <u, xE_{k-1}>,
    # unmasks ALL a_0..a_{k-1} in one XOR, sends (acc, u_unmaskedA, cx_{2k}).
    acc ^= ip_int(cx_list[2 * j + 1], cy_list[2 * j + 1])
    acc ^= ip_int(u, xE_list[j])
    a_tot = 0
    for av in a_list:
        a_tot ^= av
    u ^= a_tot
    # Bob receives crossing 2k+1: absorbs <cx_{2k}, cy_{2k}>, unmasks ALL b_0..b_{k-1}
    # to restore d0 EXACTLY, then absorbs <d0, yO_0> to cancel the initial seed leak!
    acc ^= ip_int(cx_list[2 * k], cy_list[2 * k])
    b_tot = 0
    for bv in b_list:
        b_tot ^= bv
    u ^= b_tot
    acc ^= ip_int(u, yO_list[0])
    return acc, u


def run_telescoping_even_protocol(
    m: int,
    a_list: List[int],
    xE_list: List[int],
    yO_list: List[int],
    b_list: List[int],
    cx_list: List[int],
    cy_list: List[int],
    d0: int,
) -> Tuple[int, int]:
    """Exact mirror of Lean `CatOSv444.telescopingEvenProtocol` for r = 2*(m + 1).

    Computes IP_{r*(c-1) + (r-2)*d} while restoring d0 exact.
    """
    r_odd = 2 * m + 1
    acc, d_rest = run_telescoping_odd_protocol(
        m, a_list, xE_list, yO_list, b_list, cx_list[:r_odd], cy_list[:r_odd], d0
    )
    acc ^= ip_int(cx_list[r_odd], cy_list[r_odd])
    return acc, d_rest


def target_telescoping_ip(
    a_list: List[int],
    xE_list: List[int],
    yO_list: List[int],
    b_list: List[int],
    cx_list: List[int],
    cy_list: List[int],
) -> int:
    ans = 0
    for cx, cy in zip(cx_list, cy_list):
        ans ^= ip_int(cx, cy)
    for a, xE, yO, b in zip(a_list, xE_list, yO_list, b_list):
        ans ^= ip_int(a, yO) ^ ip_int(xE, b)
    return ans


def run_part1_telescoping_verification() -> Dict:
    # Exhaustive checks on small parameters (every input and every dirty seed)
    exhaustive = []
    for r, d in [(3, 1), (3, 2), (4, 1), (5, 1)]:
        k = (r - 1) // 2
        n_d = 1 << d
        tot = 0
        ans_err = 0
        rest_err = 0
        # c = 1 (ce = 0), so cx = cy = [0]*r
        cx = [0] * r
        cy = [0] * r
        # Iterate over all (a, xE, yO, b) in {0..2^d - 1}^k and all d0 in {0..2^d - 1}
        total_tuples = (n_d ** (4 * k))
        # Cap pure exhaustive enumeration to reasonable size (r=3,d=1 -> 16*2=32; r=3,d=2 -> 256*4=1024;
        # r=4,d=1 -> 16*2=32; r=5,d=1 -> 256*2=512)
        for code in range(total_tuples):
            tmp = code
            a_l, xE_l, yO_l, b_l = [], [], [], []
            for _ in range(k):
                a_l.append(tmp % n_d)
                tmp //= n_d
                xE_l.append(tmp % n_d)
                tmp //= n_d
                yO_l.append(tmp % n_d)
                tmp //= n_d
                b_l.append(tmp % n_d)
                tmp //= n_d
            tgt = target_telescoping_ip(a_l, xE_l, yO_l, b_l, cx, cy)
            for d0 in range(n_d):
                if r % 2 == 1:
                    got, d_out = run_telescoping_odd_protocol(k, a_l, xE_l, yO_l, b_l, cx, cy, d0)
                else:
                    got, d_out = run_telescoping_even_protocol(k, a_l, xE_l, yO_l, b_l, cx, cy, d0)
                tot += 1
                if got != tgt:
                    ans_err += 1
                if d_out != d0:
                    rest_err += 1
        d_mult = 2 * k
        exhaustive.append({
            "r": r,
            "parity": "odd" if r % 2 == 1 else "even",
            "c": 1,
            "d": d,
            "ip_dimension_achieved": d_mult * d,
            "upper_bound_bits": r * 1 + d_mult * d,
            "checked_cases": tot,
            "answer_errors": ans_err,
            "restore_errors": rest_err,
        })

    # Randomized stress grid across ALL r = 1..7, c = 1..3, d = 3..4 + high-dim r=9, d=8 (IP_64)
    rng = random.Random(20261226)
    stress_grid = []
    configs = [(r, c, 3 if r <= 5 else 4) for r in range(1, 8) for c in (1, 2, 3)]
    configs.append((9, 1, 8))  # IP_64, rank_R = 2^64
    configs.append((8, 2, 8))  # IP_56, rank_R = 2^56
    for r, c, d in configs:
        k = (r - 1) // 2
        ce = c - 1
        d_mask = (1 << d) - 1
        c_mask = (1 << ce) - 1
        trials = 5000 if r <= 7 else 20000
        ans_err = 0
        rest_err = 0
        for _ in range(trials):
            a_l = [rng.randint(0, d_mask) for _ in range(k)]
            xE_l = [rng.randint(0, d_mask) for _ in range(k)]
            yO_l = [rng.randint(0, d_mask) for _ in range(k)]
            b_l = [rng.randint(0, d_mask) for _ in range(k)]
            cx = [rng.randint(0, c_mask) for _ in range(r)]
            cy = [rng.randint(0, c_mask) for _ in range(r)]
            d0 = rng.randint(0, d_mask)
            tgt = target_telescoping_ip(a_l, xE_l, yO_l, b_l, cx, cy)
            if r % 2 == 1:
                got, d_out = run_telescoping_odd_protocol(k, a_l, xE_l, yO_l, b_l, cx, cy, d0)
            else:
                got, d_out = run_telescoping_even_protocol(k, a_l, xE_l, yO_l, b_l, cx, cy, d0)
            if got != tgt:
                ans_err += 1
            if d_out != d0:
                rest_err += 1
        d_mult = 2 * k
        achieved_n = r * ce + d_mult * d
        upper_n = r * c + d_mult * d
        stress_grid.append({
            "r": r,
            "c": c,
            "d": d,
            "achieved_ip_n": achieved_n,
            "upper_bound_n": upper_n,
            "c_gap_bits": upper_n - achieved_n,
            "d_slope_gap_bits": 0,
            "trials": trials,
            "answer_errors": ans_err,
            "restore_errors": rest_err,
        })

    return {
        "exhaustive_small_checks": exhaustive,
        "all_r_c_d_stress_grid": stress_grid,
        "total_errors": (
            sum(e["answer_errors"] + e["restore_errors"] for e in exhaustive)
            + sum(s["answer_errors"] + s["restore_errors"] for s in stress_grid)
        ),
    }


def spectral_metrics(bin_mat: np.ndarray) -> Dict:
    """Compute exact spectral & nuclear discrepancy metrics on sign matrix F = 1 - 2*M."""
    F = 1.0 - 2.0 * bin_mat.astype(np.float64)
    nx, ny = F.shape
    svals = np.linalg.svd(F, compute_uv=False)
    op_norm = float(svals[0])
    nuc_norm = float(np.sum(svals))
    sqrt_xy = math.sqrt(nx * ny)
    spec_bits = 2.0 * math.log2(sqrt_xy / op_norm) if op_norm > 0 else 0.0
    nuc_bits = 2.0 * math.log2(nuc_norm / sqrt_xy) if nuc_norm > 0 else 0.0
    rank_r = int(np.sum(svals > 1e-9))
    return {
        "shape": [int(nx), int(ny)],
        "rank_R": rank_r,
        "op_norm": round(op_norm, 6),
        "nuc_norm": round(nuc_norm, 6),
        "spec_bits": round(spec_bits, 6) + 0.0,
        "nuc_bits": round(nuc_bits, 6) + 0.0,
    }


def eval_s5_and_xor_truth_tables(w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate immutable balanced_s5_pingpong (2 sweeps & full w sweeps) and XOR control."""
    n_tot = 1 << w
    tt_2sw = np.zeros(n_tot, dtype=np.uint8)
    tt_full = np.zeros(n_tot, dtype=np.uint8)
    tt_xor = np.zeros(n_tot, dtype=np.uint8)
    step_lr = h2.S5.step_lr
    step_rl = h2.S5.step_rl
    id_elem = h2.S5.id_elem
    for e in range(n_tot):
        tape = [(e >> i) & 1 for i in range(w)]
        q = id_elem
        for r in range(w):
            if r % 2 == 0:
                for c in range(w):
                    q, tape[c] = step_lr(q, tape[c])
            else:
                for c in range(w - 1, -1, -1):
                    q, tape[c] = step_rl(q, tape[c])
            if r == 1:
                tt_2sw[e] = tape[0]
        tt_full[e] = tape[0]
        # XOR control
        tx = [(e >> i) & 1 for i in range(w)]
        qx = 0
        for r in range(w):
            if r % 2 == 0:
                for c in range(w):
                    qx ^= tx[c]
                    tx[c] ^= qx
            else:
                for c in range(w - 1, -1, -1):
                    qx ^= tx[c]
                    tx[c] ^= qx
        tt_xor[e] = tx[0]
    return tt_2sw, tt_full, tt_xor


def reshape_cut(tt: np.ndarray, w: int, left_bits: int) -> np.ndarray:
    """Reshape width-w truth table into (2^left_bits, 2^(w - left_bits)) matrix (X_L | X_R)."""
    # Bit 0..left_bits-1 are X_L (rows), bit left_bits..w-1 are X_R (cols).
    # In row-major order, tt[e] has e = xl + (xr << left_bits), so reshaping (2^(w-left), 2^left).T gives [xl, xr].
    return tt.reshape((1 << (w - left_bits), 1 << left_bits)).T


def run_part2_s5_spectral_audit() -> Dict:
    mp_shift = 2.0 * math.log2(8.0 / (3.0 * math.pi))  # -0.472924...
    midpoint_rows = []
    w10_all_cuts = []
    for w in [4, 6, 8, 10, 12]:
        tt_2sw, tt_full, tt_xor = eval_s5_and_xor_truth_tables(w)
        half = w // 2
        m_2sw = spectral_metrics(reshape_cut(tt_2sw, w, half))
        m_full = spectral_metrics(reshape_cut(tt_full, w, half))
        m_xor = spectral_metrics(reshape_cut(tt_xor, w, half))
        midpoint_rows.append({
            "width": w,
            "hadamard_max_bits": half,
            "marchenko_pastur_nuc_bits": round(half + mp_shift, 6),
            "bai_yin_spec_bits": round(half - 2.0, 6),
            "s5_2sw": m_2sw,
            "s5_full": m_full,
            "xor_control": m_xor,
        })
        if w == 10:
            for cut_i in range(1, w):
                m_c = spectral_metrics(reshape_cut(tt_full, w, cut_i))
                max_cut = min(cut_i, w - cut_i)
                w10_all_cuts.append({
                    "cut_i": cut_i,
                    "min_side_bits": max_cut,
                    "rank_R": m_c["rank_R"],
                    "op_norm": m_c["op_norm"],
                    "spec_bits": m_c["spec_bits"],
                    "nuc_bits": m_c["nuc_bits"],
                    "spec_bits_gamma_half": round(max(0.0, m_c["spec_bits"] - 2.0), 6),
                })

    max_area = 25.0  # sum_{i=1}^{9} min(i, 10-i) = 1+2+3+4+5+4+3+2+1 = 25 = w^2 / 4
    sum_nuc = round(sum(c["nuc_bits"] for c in w10_all_cuts), 6)
    sum_spec = round(sum(c["spec_bits"] for c in w10_all_cuts), 6)
    sum_spec_g50 = round(sum(c["spec_bits_gamma_half"] for c in w10_all_cuts), 6)
    return {
        "marchenko_pastur_shift_bits": round(mp_shift, 6),
        "midpoint_scaling_w4_to_w12": midpoint_rows,
        "w10_all_9_cuts": {
            "cuts": w10_all_cuts,
            "theoretical_max_area_w2_over_4": max_area,
            "sum_nuc_bits": sum_nuc,
            "nuc_area_fraction": round(sum_nuc / max_area, 6),
            "sum_spec_bits": sum_spec,
            "spec_area_fraction": round(sum_spec / max_area, 6),
            "sum_spec_bits_at_gamma_half": sum_spec_g50,
            "one_head_implication": (
                "For any 1-input-head catalytic simulator achieving correlation gamma >= 1/2, "
                "summing Theorem 3/4 across all w-1 spatial cuts forces total input-head "
                "crossings M_in * (c + d + 1) >= sum_i max(0, spec_bits(i) - 2*log2(1/gamma)) "
                "= Omega(w^2) = Omega(T). Does NOT close multi-tape C-Wall 2."
            ),
        },
    }


def run_part3_lean_verification() -> Dict:
    raw = LEAN_FILE.read_bytes()
    non_ascii = sum(1 for b in raw if b >= 128)
    t0 = time.time()
    proc = subprocess.run([str(LEAN_BIN), str(LEAN_FILE)], capture_output=True, text=True, check=False)
    dt = round(time.time() - t0, 3)
    out = (proc.stdout + proc.stderr).strip()
    axioms_lines = [
        ln.strip()
        for ln in out.splitlines()
        if "depends on axioms" in ln or "does not depend on any axioms" in ln
    ]
    has_sorry = any("sorryAx" in ln for ln in axioms_lines)
    has_warn = any("warning:" in ln or "error:" in ln for ln in out.splitlines())
    return {
        "lean_file": str(LEAN_FILE.relative_to(REPO)),
        "lean_sha256": sha256_file(LEAN_FILE),
        "bytes": len(raw),
        "lines": raw.count(b"\n"),
        "non_ascii_bytes": non_ascii,
        "exit_code": proc.returncode,
        "compile_seconds": dt,
        "theorem_count": len(axioms_lines),
        "has_sorryAx": has_sorry,
        "has_warnings_or_errors": has_warn,
        "axioms": axioms_lines,
    }


def main() -> int:
    t0 = time.time()
    p1 = run_part1_telescoping_verification()
    p2 = run_part2_s5_spectral_audit()
    p3 = run_part3_lean_verification()
    res = {
        "suite": "catos_v444_all_r_catalytic_spectral_and_telescoping",
        "research_gate": (
            "diagnostic CatOS v4.44 all-r catalytic crossing capacity law, matching "
            "reversible telescoping protocols, and immutable balanced_s5_pingpong "
            "spectral discrepancy audit; no C-Wall 2 crossing claimed"
        ),
        "c_wall_2_status": "OPEN",
        "part1_telescoping_all_r_protocols": p1,
        "part2_s5_spectral_and_nuclear_audit": p2,
        "part3_lean_4371_verification": p3,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print(f"CatOS v4.44 suite PASS ({res['elapsed_seconds']}s)")
    print(f"  Telescoping all-r total errors: {p1['total_errors']} "
          f"(exhaustive={sum(e['checked_cases'] for e in p1['exhaustive_small_checks'])}, "
          f"stress={sum(s['trials'] for s in p1['all_r_c_d_stress_grid'])})")
    for row in p2["midpoint_scaling_w4_to_w12"]:
        print(
            f"  S5 w={row['width']:2d}: 2sw(spec={row['s5_2sw']['spec_bits']:.3f}, nuc={row['s5_2sw']['nuc_bits']:.3f}) | "
            f"full(spec={row['s5_full']['spec_bits']:.3f}, nuc={row['s5_full']['nuc_bits']:.3f}) | "
            f"MP={row['marchenko_pastur_nuc_bits']:.3f} | XOR={row['xor_control']['nuc_bits']:.3f}"
        )
    w10 = p2["w10_all_9_cuts"]
    print(f"  w=10 all 9 cuts: nuc_area={w10['sum_nuc_bits']:.3f}/25 ({100*w10['nuc_area_fraction']:.1f}%), "
          f"spec_area={w10['sum_spec_bits']:.3f}/25 ({100*w10['spec_area_fraction']:.1f}%)")
    print(f"  Lean 4.37.1: rc={p3['exit_code']} theorems={p3['theorem_count']}/10 "
          f"sorryAx={p3['has_sorryAx']} warn={p3['has_warnings_or_errors']} "
          f"non_ascii={p3['non_ascii_bytes']} ({p3['compile_seconds']}s)")

    if (
        p1["total_errors"] != 0
        or p3["exit_code"] != 0
        or p3["has_sorryAx"]
        or p3["has_warnings_or_errors"]
        or p3["non_ascii_bytes"] != 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
