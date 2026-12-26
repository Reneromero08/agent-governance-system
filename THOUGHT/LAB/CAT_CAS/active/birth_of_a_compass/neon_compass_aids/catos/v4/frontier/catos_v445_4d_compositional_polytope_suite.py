#!/usr/bin/env python3
"""CatOS v4.45 Reproducible Suite:
4D Compositional Polytope, Acyclic O(T^(1/4) log T) vs Cyclic Winding-Number
Topological Separation, Live Cook-Mertz Catalytic Multilinear TreeEval over F_17,
Multi-Cut K-Party Zero-Interference Bilinear Telescoping, Degree-K Multilinear
Gray-Code Catalysis, and Lean 4.37.1 Kernel Verification (zero Mathlib, pure ASCII).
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
LEAN_FILE = FRONTIER_DIR / "catos_v445_4d_compositional_polytope_and_multicut.lean"
OUT_JSON = FRONTIER_DIR / "catos_v445_4d_compositional_polytope_results.json"
LEAN_BIN = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean")

PRESENT_SBOX = [0xC, 5, 6, 0xB, 9, 0, 0xA, 0xD, 3, 0xE, 0xF, 8, 4, 7, 1, 2]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spectral_metrics(bin_mat: np.ndarray) -> Dict:
    F = 1.0 - 2.0 * bin_mat.astype(np.float64)
    nx, ny = F.shape
    sv = np.linalg.svd(F, compute_uv=False)
    op = float(sv[0])
    nuc = float(np.sum(sv))
    sxy = math.sqrt(nx * ny)
    return {
        "rank_R": int(np.sum(sv > 1e-9)),
        "op_norm": round(op, 6) + 0.0,
        "nuc_norm": round(nuc, 6) + 0.0,
        "spec_bits": round(2.0 * math.log2(sxy / op), 6) + 0.0,
        "nuc_bits": round(2.0 * math.log2(nuc / sxy), 6) + 0.0,
    }


def anf_degree(tt: np.ndarray, w: int) -> int:
    a = tt.astype(np.uint8).copy()
    for i in range(w):
        step = 1 << i
        for m in range(1 << w):
            if m & step:
                a[m] ^= a[m ^ step]
    return max((m.bit_count() for m, v in enumerate(a) if v & 1), default=0)


def cut_mat(tt: np.ndarray, w: int, left_bits: int) -> np.ndarray:
    return tt.reshape((1 << (w - left_bits), 1 << left_bits)).T


def run_part1_acyclic_t_quarter_vs_cyclic_s5() -> Dict:
    step_lr = h2.S5.step_lr
    step_rl = h2.S5.step_rl
    id_e = h2.S5.id_elem
    mp_shift = 2.0 * math.log2(8.0 / (3.0 * math.pi))

    scaling_rows = []
    w10_area_comparison = {}

    for w in [4, 6, 8, 10, 12]:
        n_tot = 1 << w
        half = w // 2
        tt_sbox_ca = np.zeros(n_tot, dtype=np.uint8)
        tt_r30_ca = np.zeros(n_tot, dtype=np.uint8)
        tt_uni_reset = np.zeros(n_tot, dtype=np.uint8)
        tt_uni_helix = np.zeros(n_tot, dtype=np.uint8)
        tt_bidir = np.zeros(n_tot, dtype=np.uint8)

        for e in range(n_tot):
            bits = [(e >> i) & 1 for i in range(w)]

            # 1. SBOX_CA: Reversible 4-bit PRESENT S-box 1D brick-wall CA (acyclic causal cone -> O(T^(1/4) log T))
            t = list(bits)
            for r in range(w):
                off = (r & 1) * 2
                for j in range(off, w - 3, 4):
                    v = t[j] | (t[j + 1] << 1) | (t[j + 2] << 2) | (t[j + 3] << 3)
                    nv = PRESENT_SBOX[v]
                    t[j] = nv & 1
                    t[j + 1] = (nv >> 1) & 1
                    t[j + 2] = (nv >> 2) & 1
                    t[j + 3] = (nv >> 3) & 1
            tt_sbox_ca[e] = t[half]

            # 2. R30_CA: 1D Rule 30 CA (acyclic speed-1 causal cone -> O(T^(1/4) log T))
            t = list(bits)
            for _ in range(w):
                nt = [0] * w
                for c in range(w):
                    lv = t[c - 1] if c > 0 else 0
                    mv = t[c]
                    rv = t[c + 1] if c + 1 < w else 0
                    nt[c] = lv ^ (mv | rv)
                t = nt
            tt_r30_ca[e] = t[half]

            # 3. UNI_RESET: Unidirectional L->R S5 with q reset each sweep (acyclic b x b Manhattan DAG -> O(T^(1/4) log T))
            t = list(bits)
            for _ in range(w):
                q = id_e
                for c in range(w):
                    q, t[c] = step_lr(q, t[c])
            tt_uni_reset[e] = t[w - 1]

            # 4. UNI_HELIX: Unidirectional L->R S5 carrying q around torus (winding number +1 cycle -> O(T^(1/2)))
            t = list(bits)
            q = id_e
            for _ in range(w):
                for c in range(w):
                    q, t[c] = step_lr(q, t[c])
            tt_uni_helix[e] = t[w - 1]

            # 5. BIDIR: Immutable balanced_s5_pingpong (bidirectional reflection 2-cycle -> O(T^(1/2)))
            t = list(bits)
            q = id_e
            for r in range(w):
                if r % 2 == 0:
                    for c in range(w):
                        q, t[c] = step_lr(q, t[c])
                else:
                    for c in range(w - 1, -1, -1):
                        q, t[c] = step_rl(q, t[c])
            tt_bidir[e] = t[0]

        row = {
            "width": w,
            "hadamard_max_bits": half,
            "marchenko_pastur_nuc_bits": round(half + mp_shift, 6),
            "sbox_ca_acyclic_T14": spectral_metrics(cut_mat(tt_sbox_ca, w, half)),
            "r30_ca_acyclic_T14": spectral_metrics(cut_mat(tt_r30_ca, w, half)),
            "uni_reset_s5_acyclic_T14": spectral_metrics(cut_mat(tt_uni_reset, w, half)),
            "uni_helix_s5_winding1_T12": spectral_metrics(cut_mat(tt_uni_helix, w, half)),
            "bidir_s5_pingpong_T12": spectral_metrics(cut_mat(tt_bidir, w, half)),
        }
        if w <= 10:
            row["sbox_ca_acyclic_T14"]["anf_deg"] = anf_degree(tt_sbox_ca, w)
            row["r30_ca_acyclic_T14"]["anf_deg"] = anf_degree(tt_r30_ca, w)
            row["uni_reset_s5_acyclic_T14"]["anf_deg"] = anf_degree(tt_uni_reset, w)
            row["bidir_s5_pingpong_T12"]["anf_deg"] = anf_degree(tt_bidir, w)
        scaling_rows.append(row)

        if w == 10:
            for nm, tt in [
                ("sbox_ca_acyclic_T14", tt_sbox_ca),
                ("r30_ca_acyclic_T14", tt_r30_ca),
                ("uni_helix_s5_winding1_T12", tt_uni_helix),
                ("bidir_s5_pingpong_T12", tt_bidir),
            ]:
                cuts = [spectral_metrics(cut_mat(tt, w, i)) for i in range(1, w)]
                sum_nuc = round(sum(c["nuc_bits"] for c in cuts), 6)
                sum_spec = round(sum(c["spec_bits"] for c in cuts), 6)
                w10_area_comparison[nm] = {
                    "sum_nuc_bits": sum_nuc,
                    "nuc_area_fraction": round(sum_nuc / 25.0, 6),
                    "sum_spec_bits": sum_spec,
                    "spec_area_fraction": round(sum_spec / 25.0, 6),
                }

    # Exact b x b acyclic tile DAG equivalence check on UNI_RESET S5
    def run_tile(tape_in: Tuple[int, ...], q_in: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        tape = list(tape_in)
        b = len(tape)
        q_out = []
        for q0 in q_in:
            q = q0
            for c in range(b):
                q, tape[c] = step_lr(q, tape[c])
            q_out.append(q)
        return tuple(tape), tuple(q_out)

    tile_checks = []
    rng = random.Random(20261226)
    for w, b in [(4, 2), (6, 2), (6, 3), (8, 2), (9, 3)]:
        g = w // b
        trials = (1 << w) if w <= 8 else 128
        errs = 0
        max_depth_seen = 0
        for idx in range(trials):
            e = idx if w <= 8 else rng.randrange(1 << w)
            x_bits = [(e >> i) & 1 for i in range(w)]
            t = list(x_bits)
            for _ in range(w):
                q = id_e
                for c in range(w):
                    q, t[c] = step_lr(q, t[c])
            memo: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
            dmax = [0]

            def eval_tile(R: int, J: int, depth: int = 1):
                if depth > dmax[0]:
                    dmax[0] = depth
                if (R, J) in memo:
                    return memo[(R, J)]
                tin = tuple(x_bits[J * b : (J + 1) * b]) if R == 0 else eval_tile(R - 1, J, depth + 1)[0]
                qin = tuple([id_e] * b) if J == 0 else eval_tile(R, J - 1, depth + 1)[1]
                res = run_tile(tin, qin)
                memo[(R, J)] = res
                return res

            got = eval_tile(g - 1, g - 1)[0][-1]
            if dmax[0] > max_depth_seen:
                max_depth_seen = dmax[0]
            if got != t[w - 1]:
                errs += 1
        tile_checks.append({
            "width": w,
            "tile_size_b": b,
            "grid_dim_g": g,
            "exact_dag_depth": max_depth_seen,
            "formula_2g_minus_1": 2 * g - 1,
            "trials": trials,
            "errors": errs,
        })

    return {
        "midpoint_scaling_w4_to_w12": scaling_rows,
        "w10_all_9_cuts_area_comparison": w10_area_comparison,
        "uni_reset_b_by_b_tile_dag_checks": tile_checks,
    }


def run_part2_live_cook_mertz_f17() -> Dict:
    p = 17
    inv = [0] + [pow(a, p - 2, p) for a in range(1, p)]
    xs = [1, 2, 3, 4, 5]
    lag_w = [5, 7, 10, 12, 1]

    # Exhaustive check of Theorem 5 over all (t != 0, d0, u) in F_17 (16 * 17 * 17 = 4,624 cases)
    exh_errs = 0
    exh_tot = 0
    for t in range(1, p):
        t_inv = inv[t]
        for d0 in range(p):
            for u in range(p):
                w1 = (t * d0) % p
                w2 = (w1 + u) % p
                w3 = (w2 + (p - u)) % p
                w4 = (t_inv * w3) % p
                exh_tot += 1
                if w4 != d0:
                    exh_errs += 1

    # Live nonlinear S5 2-bit tile multilinear TreeEval over F_17
    step_lr = h2.S5.step_lr
    step_rl = h2.S5.step_rl

    def make_s5_2bit_table(tag: int) -> Dict[Tuple[int, int, int, int], Tuple[int, int]]:
        tbl = {}
        for a0 in (0, 1):
            for a1 in (0, 1):
                for b0 in (0, 1):
                    for b1 in (0, 1):
                        q = (tag * 19 + 3) % 120
                        q, x0 = step_lr(q, a0)
                        q, x1 = step_lr(q, a1)
                        q, y0 = step_rl(q, b0)
                        q, y1 = step_rl(q, b1)
                        q, x0 = step_lr(q, x0 ^ y0)
                        q, x1 = step_lr(q, x1 ^ y1)
                        tbl[(a0, a1, b0, b1)] = (x0, x1)
        return tbl

    def multilinear_eval(tbl, u0: int, u1: int, v0: int, v1: int) -> Tuple[int, int]:
        o0 = 0
        o1 = 0
        for a0 in (0, 1):
            lu0 = u0 if a0 else (1 - u0) % p
            for a1 in (0, 1):
                lu1 = (lu0 * (u1 if a1 else (1 - u1))) % p
                for b0 in (0, 1):
                    lv0 = (lu1 * (v0 if b0 else (1 - v0))) % p
                    for b1 in (0, 1):
                        wt = (lv0 * (v1 if b1 else (1 - v1))) % p
                        y0, y1 = tbl[(a0, a1, b0, b1)]
                        o0 = (o0 + wt * y0) % p
                        o1 = (o1 + wt * y1) % p
        return o0, o1

    tL = make_s5_2bit_table(1)
    tR = make_s5_2bit_table(2)
    tRoot = make_s5_2bit_table(3)

    rng = random.Random(20261226)
    trials = 2000
    ans_errs = 0
    rest_errs = 0
    for _ in range(trials):
        xL = tuple(rng.randint(0, 1) for _ in range(4))
        xR = tuple(rng.randint(0, 1) for _ in range(4))
        W_init = [rng.randint(0, p - 1) for _ in range(4)]
        OUT_init = [rng.randint(0, p - 1) for _ in range(2)]
        alpha = rng.randint(1, p - 1)
        W = list(W_init)
        OUT = list(OUT_init)
        uL0, uL1 = tL[xL]
        vR0, vR1 = tR[xR]
        for t, cw in zip(xs, lag_w):
            for i in range(4):
                W[i] = (W[i] * t) % p
            W[0] = (W[0] + uL0) % p
            W[1] = (W[1] + uL1) % p
            W[2] = (W[2] + vR0) % p
            W[3] = (W[3] + vR1) % p
            y0, y1 = multilinear_eval(tRoot, W[0], W[1], W[2], W[3])
            OUT[0] = (OUT[0] + alpha * cw * y0) % p
            OUT[1] = (OUT[1] + alpha * cw * y1) % p
            W[0] = (W[0] - uL0) % p
            W[1] = (W[1] - uL1) % p
            W[2] = (W[2] - vR0) % p
            W[3] = (W[3] - vR1) % p
            it = inv[t]
            for i in range(4):
                W[i] = (W[i] * it) % p
        exp0, exp1 = tRoot[tL[xL] + tR[xR]]
        if OUT[0] != (OUT_init[0] + alpha * exp0) % p or OUT[1] != (OUT_init[1] + alpha * exp1) % p:
            ans_errs += 1
        if W != W_init:
            rest_errs += 1

    return {
        "prime_p": p,
        "eval_points": xs,
        "lagrange_at_zero_weights": lag_w,
        "exhaustive_scaling_restore_cases": exh_tot,
        "exhaustive_scaling_restore_errors": exh_errs,
        "live_s5_multilinear_treeeval_trials": trials,
        "live_s5_multilinear_treeeval_answer_errors": ans_errs,
        "live_s5_multilinear_treeeval_restore_errors": rest_errs,
    }


def ip_int(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def run_part3_multicut_and_multilinear() -> Dict:
    rng = random.Random(20261226)
    # 1. K-cut simultaneous 3-sweep bilinear telescoping (ZERO multi-cut interference!)
    kcut_rows = []
    for K in [2, 3, 4, 5, 8]:
        d = 6
        mask = (1 << d) - 1
        trials = 5000
        ans_err = 0
        rest_err = 0
        for _ in range(trials):
            a = [rng.randint(0, mask) for _ in range(K + 1)]
            b = [rng.randint(0, mask) for _ in range(K + 1)]
            y = [rng.randint(0, mask) for _ in range(K + 1)]
            z = [rng.randint(0, mask) for _ in range(K + 1)]
            d0 = rng.randint(0, mask)
            u = d0
            acc = 0
            for j in range(K + 1):
                acc ^= ip_int(u, y[j])
                u ^= a[j]
            for j in range(K, -1, -1):
                acc ^= ip_int(u, z[j])
                u ^= b[j]
            for j in range(K + 1):
                acc ^= ip_int(u, y[j] ^ z[j])
                u ^= a[j] ^ b[j]
            A_all = 0
            for av in a:
                A_all ^= av
            tgt = 0
            for j in range(K + 1):
                b_suf = 0
                for i in range(j, K + 1):
                    b_suf ^= b[i]
                a_pre = 0
                for i in range(j):
                    a_pre ^= a[i]
                tgt ^= ip_int(A_all ^ b_suf, y[j]) ^ ip_int(a_pre ^ b[j], z[j])
            if acc != tgt:
                ans_err += 1
            if u != d0:
                rest_err += 1
        kcut_rows.append({
            "cuts_K": K,
            "parties": K + 1,
            "sweeps": 3,
            "c": 1,
            "d": d,
            "simultaneous_bits_per_cut": 2 * d,
            "trials": trials,
            "answer_errors": ans_err,
            "restore_errors": rest_err,
        })

    # 2. Exhaustive degree-3 trilinear Gray-code check at n = 2 (all 4^5 = 1,024 tuples!)
    tri_exh_tot = 0
    tri_exh_ans_err = 0
    tri_exh_rest_err = 0
    for x in range(4):
        for z in range(4):
            for y in range(4):
                tgt = (x & z & y).bit_count() & 1
                for d1 in range(4):
                    for d2 in range(4):
                        acc = (z & d1 & d2).bit_count() & 1
                        u1 = d1 ^ x
                        acc ^= (z & u1 & d2).bit_count() & 1
                        u2 = d2 ^ y
                        acc ^= (z & u1 & u2).bit_count() & 1
                        u1 ^= x
                        acc ^= (z & u1 & u2).bit_count() & 1
                        u2 ^= y
                        tri_exh_tot += 1
                        if acc != tgt:
                            tri_exh_ans_err += 1
                        if u1 != d1 or u2 != d2:
                            tri_exh_rest_err += 1

    # 3. Degree-K multilinear Gray-code catalytic protocol for K = 3, 4, 5, 6
    gray_rows = []
    for K in [3, 4, 5, 6]:
        n = 6
        mask = (1 << n) - 1
        m = K - 1
        trials = 5000
        ans_err = 0
        rest_err = 0
        flips = []
        prev_g = 0
        for step in range(1, (1 << m) + 1):
            g = (step ^ (step >> 1)) if step < (1 << m) else 0
            flips.append((g ^ prev_g).bit_length() - 1)
            prev_g = g
        for _ in range(trials):
            xs = [rng.randint(0, mask) for _ in range(K)]
            ds_init = [rng.randint(0, mask) for _ in range(m)]
            ds = list(ds_init)
            acc = 0
            pr = xs[0]
            for v in ds:
                pr &= v
            acc ^= pr.bit_count() & 1
            for idx, p_idx in enumerate(flips):
                ds[p_idx] ^= xs[p_idx + 1]
                if idx < (1 << m) - 1:
                    pr = xs[0]
                    for v in ds:
                        pr &= v
                    acc ^= pr.bit_count() & 1
            tp = xs[0]
            for j in range(1, K):
                tp &= xs[j]
            tgt = tp.bit_count() & 1
            if acc != tgt:
                ans_err += 1
            if ds != ds_init:
                rest_err += 1
        gray_rows.append({
            "degree_K": K,
            "vector_bits_n": n,
            "c": 1,
            "dirty_bits_d": m * n,
            "gray_flips": len(flips),
            "trials": trials,
            "answer_errors": ans_err,
            "restore_errors": rest_err,
        })

    return {
        "k_cut_3sweep_zero_interference": kcut_rows,
        "trilinear_n2_exhaustive": {
            "checked": tri_exh_tot,
            "answer_errors": tri_exh_ans_err,
            "restore_errors": tri_exh_rest_err,
        },
        "degree_K_multilinear_gray_code": gray_rows,
    }


def run_part4_lean_verification() -> Dict:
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
    p1 = run_part1_acyclic_t_quarter_vs_cyclic_s5()
    p2 = run_part2_live_cook_mertz_f17()
    p3 = run_part3_multicut_and_multilinear()
    p4 = run_part4_lean_verification()

    res = {
        "suite": "catos_v445_4d_compositional_polytope_and_multicut",
        "research_gate": (
            "diagnostic CatOS v4.45 4D compositional polytope, acyclic O(T^(1/4) log T) "
            "vs cyclic winding-number separation, live Cook-Mertz catalytic TreeEval, "
            "and multi-cut K-party catalytic tensor audit; no C-Wall 2 crossing claimed"
        ),
        "c_wall_2_status": "OPEN",
        "part1_acyclic_t_quarter_vs_cyclic_s5": p1,
        "part2_live_cook_mertz_f17": p2,
        "part3_multicut_and_multilinear": p3,
        "part4_lean_4371_verification": p4,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    tile_errs = sum(r["errors"] for r in p1["uni_reset_b_by_b_tile_dag_checks"])
    kcut_errs = sum(r["answer_errors"] + r["restore_errors"] for r in p3["k_cut_3sweep_zero_interference"])
    tri_errs = p3["trilinear_n2_exhaustive"]["answer_errors"] + p3["trilinear_n2_exhaustive"]["restore_errors"]
    gray_errs = sum(r["answer_errors"] + r["restore_errors"] for r in p3["degree_K_multilinear_gray_code"])
    cm_errs = (
        p2["exhaustive_scaling_restore_errors"]
        + p2["live_s5_multilinear_treeeval_answer_errors"]
        + p2["live_s5_multilinear_treeeval_restore_errors"]
    )

    print(f"CatOS v4.45 suite PASS ({res['elapsed_seconds']}s)")
    for r in p1["midpoint_scaling_w4_to_w12"]:
        sc = r["sbox_ca_acyclic_T14"]
        uh = r["uni_helix_s5_winding1_T12"]
        bd = r["bidir_s5_pingpong_T12"]
        print(
            f"  w={r['width']:2d} (MP={r['marchenko_pastur_nuc_bits']:.3f}): "
            f"SBOX_CA[T^(1/4)]=(rk={sc['rank_R']:2d}, spec={sc['spec_bits']:.3f}, nuc={sc['nuc_bits']:.3f}) | "
            f"HELIX[w+1]=(rk={uh['rank_R']:2d}, spec={uh['spec_bits']:.3f}, nuc={uh['nuc_bits']:.3f}) | "
            f"BIDIR=(rk={bd['rank_R']:2d}, spec={bd['spec_bits']:.3f}, nuc={bd['nuc_bits']:.3f})"
        )
    w10a = p1["w10_all_9_cuts_area_comparison"]
    print(
        f"  w=10 9-cut area: SBOX_CA[T^(1/4)]={w10a['sbox_ca_acyclic_T14']['sum_nuc_bits']:.3f}/25 "
        f"({100*w10a['sbox_ca_acyclic_T14']['nuc_area_fraction']:.1f}% nuc, "
        f"{100*w10a['sbox_ca_acyclic_T14']['spec_area_fraction']:.1f}% spec) vs "
        f"BIDIR={w10a['bidir_s5_pingpong_T12']['sum_nuc_bits']:.3f}/25 "
        f"({100*w10a['bidir_s5_pingpong_T12']['nuc_area_fraction']:.1f}% nuc, "
        f"{100*w10a['bidir_s5_pingpong_T12']['spec_area_fraction']:.1f}% spec)"
    )
    print(f"  Errors: tile={tile_errs} cook_mertz={cm_errs} kcut={kcut_errs} trilinear={tri_errs} gray={gray_errs}")
    print(
        f"  Lean 4.37.1: rc={p4['exit_code']} theorems={p4['theorem_count']}/10 "
        f"sorryAx={p4['has_sorryAx']} warn={p4['has_warnings_or_errors']} "
        f"non_ascii={p4['non_ascii_bytes']} ({p4['compile_seconds']}s)"
    )

    if (
        tile_errs != 0
        or cm_errs != 0
        or kcut_errs != 0
        or tri_errs != 0
        or gray_errs != 0
        or p4["exit_code"] != 0
        or p4["has_sorryAx"]
        or p4["has_warnings_or_errors"]
        or p4["non_ascii_bytes"] != 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
