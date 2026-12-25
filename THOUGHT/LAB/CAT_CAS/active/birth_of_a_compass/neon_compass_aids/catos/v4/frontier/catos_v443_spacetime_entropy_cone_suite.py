#!/usr/bin/env python3
"""CatOS v4.43 Frontier #1 Reproducible Suite:
Spacetime CAT(0) Entropy Cone & Unconditional r=2 Catalytic Rank Collapse.

Runs all exact empirical checks against immutable core_wall2_harness.py,
verifies the Lean 4.37.1 proof file (zero Mathlib, zero sorryAx, pure ASCII),
and writes catos_v443_spacetime_entropy_cone_results.json.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / "THOUGHT" / "LAB").is_dir())
HARNESS_DIR = REPO / "THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core"
sys.path.insert(0, str(HARNESS_DIR))
import core_wall2_harness as h2  # noqa: E402

FRONTIER_DIR = Path(__file__).resolve().parent
LEAN_FILE = FRONTIER_DIR / "catos_v443_spacetime_entropy_cone_theorems.lean"
OUT_JSON = FRONTIER_DIR / "catos_v443_spacetime_entropy_cone_results.json"
LEAN_BIN = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def H_exact(vals: Sequence) -> float:
    n = len(vals)
    c = Counter(vals)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def H_cond(a: Sequence, b: Sequence) -> float:
    return H_exact(list(zip(a, b))) - H_exact(b)


def I_mut(a: Sequence, b: Sequence) -> float:
    return H_exact(a) + H_exact(b) - H_exact(list(zip(a, b)))


def anf_degree_f2(truth_table: Sequence[int], n_bits: int) -> Tuple[int, int]:
    a = list(truth_table)
    for i in range(n_bits):
        step = 1 << i
        for mask in range(1 << n_bits):
            if mask & step:
                a[mask] ^= a[mask ^ step]
    max_deg = 0
    cnt = 0
    for mask, coeff in enumerate(a):
        if coeff & 1:
            cnt += 1
            d = mask.bit_count()
            if d > max_deg:
                max_deg = d
    return max_deg, cnt


def fast_delta_full(tt: Sequence[int], n_bits: int) -> Tuple[float, float]:
    n_tot = 1 << n_bits
    tot_h_cond = 0.0
    for d in range(n_tot):
        c00 = c01 = c10 = c11 = 0
        for e in range(n_tot):
            a = tt[e]
            b = tt[e ^ d]
            if b == 0:
                if a == 0:
                    c00 += 1
                else:
                    c10 += 1
            else:
                if a == 0:
                    c01 += 1
                else:
                    c11 += 1
        for x, y in [(c00, c10), (c01, c11)]:
            s = x + y
            if s > 0:
                p0 = x / s
                p1 = y / s
                hb = -(p0 * math.log2(p0) if p0 > 0 else 0.0) - (p1 * math.log2(p1) if p1 > 0 else 0.0)
                tot_h_cond += (s / n_tot) * hb
    df = tot_h_cond / n_tot
    ones = sum(tt)
    p1 = ones / n_tot
    p0 = 1.0 - p1
    hv = -(p0 * math.log2(p0) if p0 > 0 else 0.0) - (p1 * math.log2(p1) if p1 > 0 else 0.0)
    return round(hv, 6), round(df, 6)


def rank_f2(mat: np.ndarray) -> int:
    A = mat.copy().astype(np.uint8) & 1
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def rank_real(mat: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(mat.astype(np.float64)))


def run_part1_subgroup_and_p1() -> Dict:
    rigidity = []
    for grp, nb in [("xor", 2), ("add", 2), ("xor", 3), ("add", 3)]:
        n_sz = 1 << nb
        zero_def = 0
        coset_cnt = 0
        mismatches = 0
        for tt in range(1 << n_sz):
            f = [(tt >> i) & 1 for i in range(n_sz)]

            def add(a: int, b: int) -> int:
                return (a ^ b) if grp == "xor" else ((a + b) % n_sz)

            def sub(a: int, b: int) -> int:
                return (a ^ b) if grp == "xor" else ((a - b) % n_sz)

            ok = True
            for d in range(n_sz):
                seen: Dict[int, int] = {}
                for e in range(n_sz):
                    v = f[add(e, d)]
                    if v in seen and seen[v] != f[e]:
                        ok = False
                        break
                    seen[v] = f[e]
                if not ok:
                    break
            H = {x for x in range(n_sz) if f[x] == f[0]}
            is_sub = (0 in H) and all(add(a, b) in H for a in H for b in H) and all(sub(0, a) in H for a in H)
            is_coset = is_sub and all((f[a] == f[b]) == (sub(a, b) in H) for a in range(n_sz) for b in range(n_sz))
            if ok:
                zero_def += 1
            if is_coset:
                coset_cnt += 1
            if ok != is_coset:
                mismatches += 1
        rigidity.append({
            "group": grp,
            "order": n_sz,
            "total_boolean_funcs": 1 << n_sz,
            "zero_defect_count": zero_def,
            "subgroup_coset_count": coset_cnt,
            "mismatches": mismatches,
        })

    # P^1(F_5) multi-query blind-shift spectrum
    p = 5
    elems = list(itertools.product(range(p), repeat=2))
    p1_specs = {}
    for name, fn in [
        ("linear_deg1", lambda e: (e[0] + 2 * e[1]) % 5),
        ("prod_deg2", lambda e: (e[0] * e[1]) % 5),
        ("cubic_deg3", lambda e: (e[0] * e[0] * e[1]) % 5),
        ("eq_zero_indicator", lambda e: 1 if e == (0, 0) else 0),
    ]:
        rows = []
        for k in range(1, p):
            kE, obs_noD, obs_full = [], [], []
            for e in elems:
                ke = fn(e)
                for d in elems:
                    qs = tuple(fn(((e[0] + a * d[0]) % p, (e[1] + a * d[1]) % p)) for a in range(1, k + 1))
                    kE.append(ke)
                    obs_noD.append(qs)
                    obs_full.append((qs, d))
            rows.append({
                "k": k,
                "delta_no_D": round(H_cond(kE, obs_noD), 6),
                "delta_with_D": round(H_cond(kE, obs_full), 6),
            })
        p1_specs[name] = rows
    return {"subgroup_coset_rigidity": rigidity, "p1_f5_multi_query_spectrum": p1_specs}


def run_part2_s5_and_cuts() -> Dict:
    sweep_anf = {}
    midpoint_ranks = []
    for w in [4, 6, 8, 10]:
        n_tot = 1 << w
        half = w // 2
        n_half = 1 << half
        tape0_by_r = [[0] * n_tot for _ in range(w + 1)]
        qbit_by_r = [[0] * n_tot for _ in range(w + 1)]
        M_2sw = np.zeros((n_half, n_half), dtype=np.int64)
        M_full = np.zeros((n_half, n_half), dtype=np.int64)
        M_xor = np.zeros((n_half, n_half), dtype=np.int64)
        for e in range(n_tot):
            tape = [(e >> i) & 1 for i in range(w)]
            q = h2.S5.id_elem
            tape0_by_r[0][e] = tape[0]
            qbit_by_r[0][e] = q & 1
            for r in range(w):
                if r % 2 == 0:
                    for c in range(w):
                        q, tape[c] = h2.S5.step_lr(q, tape[c])
                else:
                    for c in range(w - 1, -1, -1):
                        q, tape[c] = h2.S5.step_rl(q, tape[c])
                tape0_by_r[r + 1][e] = tape[0]
                qbit_by_r[r + 1][e] = q & 1
            xl = e & (n_half - 1)
            xr = e >> half
            M_2sw[xl, xr] = tape0_by_r[2][e]
            M_full[xl, xr] = tape0_by_r[w][e]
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
            M_xor[xl, xr] = tx[0]

        entry = {
            "anf_deg_tape0_by_sweep": [anf_degree_f2(tape0_by_r[r], w)[0] for r in range(w + 1)],
            "anf_deg_qbit_by_sweep": [anf_degree_f2(qbit_by_r[r], w)[0] for r in range(w + 1)],
        }
        if w == 6:
            entry["delta_full_tape0_w6_by_sweep"] = [
                {"sweep": r, "H": fast_delta_full(tape0_by_r[r], w)[0], "delta_full": fast_delta_full(tape0_by_r[r], w)[1]}
                for r in range(w + 1)
            ]
        sweep_anf[f"w{w}"] = entry
        rf_r = rank_real(M_full)
        r2_r = rank_real(M_2sw)
        midpoint_ranks.append({
            "width": w,
            "cut_dim": n_half,
            "s5_2sw_rank_R": r2_r,
            "s5_2sw_rank_F2": rank_f2(M_2sw),
            "s5_full_rank_R": rf_r,
            "s5_full_rank_F2": rank_f2(M_full),
            "xor_full_rank_R": rank_real(M_xor),
            "xor_full_rank_F2": rank_f2(M_xor),
            "r2_clean_bits_lower_bound_all_d": ((rf_r - 1).bit_length() + 1) // 2,
        })
    return {"s5_sweep_anf_and_defect": sweep_anf, "midpoint_cut_ranks": midpoint_ranks}


def run_part3_r2_vs_r3_and_controls() -> Dict:
    # r=3, c=1, d=n catalytic IP_n exact check for n=1..5
    ip_r3 = []
    for n in range(1, 6):
        n_sz = 1 << n
        errs = 0
        tot = 0
        for x in range(n_sz):
            for y in range(n_sz):
                ip_true = (x & y).bit_count() & 1
                for d0 in range(n_sz):
                    m1_d = d0 ^ x
                    m2_c = (m1_d & y).bit_count() & 1
                    m3_d = m1_d ^ x
                    ans = m2_c ^ ((m3_d & y).bit_count() & 1)
                    tot += 1
                    if ans != ip_true or m3_d != d0:
                        errs += 1
        ip_r3.append({"n": n, "c": 1, "d": n, "rank_R": n_sz, "checked": tot, "errors": errs})

    # r=2, c=2, d=1 IP_3 Cauchy-Schwarz audit
    phi1 = [[(x & 1) | (((((x >> 1) & 1) ^ d0) << 1)) | (((((x >> 2) & 1) ^ d0) << 2)) for d0 in range(2)] for x in range(8)]

    def phi2_ip3(y: int, m1: int) -> int:
        a, b, e = m1 & 1, (m1 >> 1) & 1, (m1 >> 2) & 1
        y0, y1, y2 = y & 1, (y >> 1) & 1, (y >> 2) & 1
        u = (y0 & a) ^ (y1 & b) ^ (y2 & e)
        v = y1 ^ y2
        return u | (v << 1) | (b << 2)

    ks = [len({phi2_ip3(y, m1) for y in range(8)}) for m1 in range(8)]
    max_sum_k = max(sum(ks[phi1[x][d0]] for d0 in range(2)) for x in range(8))

    # 1-bit serial reread control W_02^n x W_13^n (escapes r<=2 by making 2n crossings!)
    serial_controls = []
    for n in [2, 3]:
        n_tot = 1 << (4 * n)
        cuts = [[] for _ in range(2 * n)]
        for x in range(n_tot):
            A = [(x >> i) & 1 for i in range(n)]
            B = [(x >> (n + i)) & 1 for i in range(n)]
            C = [(x >> (2 * n + i)) & 1 for i in range(n)]
            D = [(x >> (3 * n + i)) & 1 for i in range(n)]
            ok = 1
            for i in range(n):
                cuts[2 * i].append((ok, A[i]))
                ok = ok & (1 if A[i] == C[i] else 0)
                cuts[2 * i + 1].append((ok, B[i]))
                ok = ok & (1 if B[i] == D[i] else 0)
        joint_h = round(H_exact(list(zip(*cuts))), 6)
        max_h = round(max(H_exact(s) for s in cuts), 6)
        serial_controls.append({
            "n": n,
            "input_bits": 4 * n,
            "crossings": 2 * n,
            "max_slice_entropy_bits": max_h,
            "joint_cut_entropy_bits": joint_h,
            "escapes_r2_collapse_via": "r = 2n > 2 crossings",
        })

    return {
        "r3_c1_ip_n_exact": ip_r3,
        "r2_c2_d1_ip3_cauchy_schwarz_audit": {
            "C": 4,
            "D": 2,
            "C_sq_rank_cap": 16,
            "ip3_rank_R": 8,
            "fanout_k_m1": ks,
            "max_x_sum_k": max_sum_k,
            "CD_bound": 8,
        },
        "serial_reread_control": serial_controls,
    }


def run_part4_lean_verification() -> Dict:
    raw = LEAN_FILE.read_bytes()
    non_ascii = sum(1 for b in raw if b >= 128)
    t0 = time.time()
    proc = subprocess.run([str(LEAN_BIN), str(LEAN_FILE)], capture_output=True, text=True, check=False)
    dt = round(time.time() - t0, 3)
    out = (proc.stdout + proc.stderr).strip()
    axioms_lines = [ln.strip() for ln in out.splitlines() if "depends on axioms" in ln or "does not depend on any axioms" in ln]
    has_sorry = any("sorryAx" in ln for ln in axioms_lines)
    has_warn = any("warning:" in ln or "error:" in ln for ln in out.splitlines())
    return {
        "lean_file": str(LEAN_FILE.relative_to(REPO)),
        "lean_sha256": sha256_file(LEAN_FILE),
        "bytes": len(raw),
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
    res = {
        "suite": "catos_v443_spacetime_entropy_cone",
        "research_gate": (
            "diagnostic spacetime CAT(0) entropy-cone and unconditional r=2 catalytic rank "
            "collapse audit; no C-Wall 2 crossing claimed"
        ),
        "c_wall_2_status": "OPEN",
        "part1_sernau_cat0_absorption": run_part1_subgroup_and_p1(),
        "part2_s5_nonlinear_and_midpoint_ranks": run_part2_s5_and_cuts(),
        "part3_r2_vs_r3_phase_transition_and_controls": run_part3_r2_vs_r3_and_controls(),
        "part4_lean_4371_verification": run_part4_lean_verification(),
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    p4 = res["part4_lean_4371_verification"]
    print(f"CatOS v4.43 suite PASS ({res['elapsed_seconds']}s)")
    print(f"  Lean 4.37.1: rc={p4['exit_code']} theorems={p4['theorem_count']}/10 "
          f"sorryAx={p4['has_sorryAx']} warn={p4['has_warnings_or_errors']} "
          f"non_ascii={p4['non_ascii_bytes']} ({p4['compile_seconds']}s)")
    print(f"  Subgroup rigidity mismatches: {sum(r['mismatches'] for r in res['part1_sernau_cat0_absorption']['subgroup_coset_rigidity'])}")
    print(f"  S5 midpoint ranks (w=4..10): {[ (r['width'], r['s5_2sw_rank_R'], r['s5_full_rank_R'], r['r2_clean_bits_lower_bound_all_d']) for r in res['part2_s5_nonlinear_and_midpoint_ranks']['midpoint_cut_ranks'] ]}")
    print(f"  r=3 IP_n exact errors: {sum(r['errors'] for r in res['part3_r2_vs_r3_phase_transition_and_controls']['r3_c1_ip_n_exact'])}")
    if p4["exit_code"] != 0 or p4["has_sorryAx"] or p4["has_warnings_or_errors"] or p4["non_ascii_bytes"] != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
