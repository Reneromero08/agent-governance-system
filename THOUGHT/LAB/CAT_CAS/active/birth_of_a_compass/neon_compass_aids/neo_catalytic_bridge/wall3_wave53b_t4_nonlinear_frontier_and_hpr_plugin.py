#!/usr/bin/env python3
"""wall3_wave53b_t4_nonlinear_frontier_and_hpr_plugin.py - Wave 53B C-Wall 3 Nonlinear Frontier & HPR26 Trade-Off.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wall3_wave53b_t4_nonlinear_frontier_and_hpr_plugin.py
MOONSHOT_BRANCH: branch_1_b3_nonlinear_thm6_treeeval
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: OPEN

Wave 53B Theory Strike (C-Wall 3 / Adaptive Catalysis):
  1. Runs live Lean-4 Theorem-6 B_3 nonlinear TreeEval candidate
     (`candidates/cand_treeeval_b3_nonlinear_catalytic.py`, 6d+3c+1o, t=4 < AGL t>=5,
     streaming only the 8-bit active x1 slice with zero 64-entry table materialized)
     directly against immutable `core_wall2_harness.py` (64/64 exact single-node + all H=8..128)
     plus standalone negative controls, recording its honest verdict (`PRUNED_LINEAR_HEIGHT_STACK`).
  2. Exact Z3 + GF(2) Subspace Mobius-Transform t=4 frontier audit:
     - (A) Positive control: (3d+1c+1o, t=4) in S_16 -> SAT (verifies Z3 finds known Thm 2B break).
     - (B) UNCONDITIONAL ALL-S_8 (3d+0c+1o, t=4) AND_3 -> UNSAT (ONLY valid WLOG translations
           U1(0)=U2(0)=0, with V completely FREE -- ZERO fixed-point assumption on V! Independently
           confirms Lean Theorem 8 in Z3).
     - (C) NEW Coset-Affine S_16 Non-Affine Restoring Witness + EXACT GF(2) Subspace Mobius-Transform
           Audit for BOTH (4d+0c, t=4) and (4d+1c peeled x_hi=1 slice, t=4):
           Proves via Z3 SAT that genuinely non-affine coset-affine restoring circuits DO exist in
           S_16 in both regimes, then computes the EXACT GF(2) basis of ALL computable functions
           f(x) in the readout span and applies the TRUE F_2 Mobius transform to EVERY basis vector
           to obtain the exact subspace dimension, exact maximum achievable ANF degree (including
           linear combinations of monomials!), and exact top-AND solvability across 8 distinct
           non-affine witnesses. Honestly marks exhaustive ALL-S_16 / ALL-S_32 (4d+1c) OPEN.
  3. Exact quantitative trade-off table comparing Theorem-6 nonlinear B_m vs HPR26 Z_6/Z_30
     (reporting BOTH encoded cell bits and exact log2(|G|) group bits!) and AGL(s+k) across
     TreeEval bit-width b = 3, 6, 9, 12.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import z3


ROOT = Path(__file__).resolve().parent
MOONSHOT = ROOT.parents[2] / "c_wall_2_multitape" / "moonshot_core"
CAND = MOONSHOT / "candidates" / "cand_treeeval_b3_nonlinear_catalytic.py"
HARNESS = MOONSHOT / "core_wall2_harness.py"
OUT_JSON = ROOT / "wall3_wave53b_t4_nonlinear_frontier_results.json"


def _z3_all_s8_3d0c_t4(timeout_ms: int = 12000) -> Dict[str, Any]:
    """UNCONDITIONAL Exact Z3 UNSAT: NO arbitrary nonlinear t=4 circuit in S_8 (3d+0c+1o) computes AND_3.

    Strictly WLOG symmetry reduction (ZERO fixed-point restriction on V!):
      1. Independent translations s2' = s2 ^ U1(0), s3' = s3 ^ U2(U1(0)) fix U1(0) = 0, U2(0) = 0.
      2. At x = 0, restoration forces V(r) = U3(U2(U1(r))) (eliminating V completely; V(0) = U3(0)).
      3. S_3 coordinate permutation on (r, x, s1, s2, s3, s4) preserves XOR and AND_3(x) identically,
         reducing all 8 values of U3(0) to the 4 Hamming-weight orbits {0, 1, 3, 7}!
    """
    t0 = time.perf_counter()
    N = 8
    orbit_results: Dict[str, Dict[str, Any]] = {}
    all_unsat = True
    for u3_0 in (0, 1, 3, 7):
        to = time.perf_counter()
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        U1 = [z3.BitVec(f"s8_{u3_0}_U1_{i}", 3) for i in range(N)]
        U2 = [z3.BitVec(f"s8_{u3_0}_U2_{i}", 3) for i in range(N)]
        U3 = [z3.BitVec(f"s8_{u3_0}_U3_{i}", 3) for i in range(N)]
        for arr in (U1, U2, U3):
            solver.add(z3.Distinct(*arr))
        solver.add(U1[0] == 0, U2[0] == 0, U3[0] == u3_0)

        def lut_bv(arr: List[z3.BitVecRef], idx: z3.BitVecRef) -> z3.BitVecRef:
            e = arr[0]
            for k in range(1, N):
                e = z3.If(idx == k, arr[k], e)
            return e

        def lut_b(arr: List[z3.BoolRef], idx: z3.BitVecRef) -> z3.BoolRef:
            e = arr[0]
            for k in range(1, N):
                e = z3.If(idx == k, arr[k], e)
            return e

        g = [z3.Bool(f"s8_{u3_0}_g_{i}") for i in range(N)]
        h1 = [z3.Bool(f"s8_{u3_0}_h1_{i}") for i in range(N)]
        h2 = [z3.Bool(f"s8_{u3_0}_h2_{i}") for i in range(N)]
        h3 = [z3.Bool(f"s8_{u3_0}_h3_{i}") for i in range(N)]
        solver.add(g[0] == False, h1[0] == False, h2[0] == False)

        # V(r) = U3(U2(U1(r))) from x = 0
        V_expr = [lut_bv(U3, lut_bv(U2, U1[r])) for r in range(N)]
        for r in range(N):
            for x in range(N):
                s1 = r ^ x
                s2 = U1[s1] ^ z3.BitVecVal(x, 3)
                s3 = lut_bv(U2, s2) ^ z3.BitVecVal(x, 3)
                if x != 0:
                    s4 = lut_bv(U3, s3) ^ z3.BitVecVal(x, 3)
                    solver.add(s4 == V_expr[r])
                o = z3.Xor(z3.Xor(g[r], h1[s1]), z3.Xor(lut_b(h2, s2), lut_b(h3, s3)))
                solver.add(o == (x == 7))

        res = solver.check()
        orbit_results[f"u3_0_eq_{u3_0}"] = {
            "status": str(res),
            "elapsed_ms": round((time.perf_counter() - to) * 1000.0, 2),
        }
        if str(res) != "unsat":
            all_unsat = False

    return {
        "regime": "3d+0c+1o_t4_ALL_S8_unconditional_4_S3_orbits",
        "status": "unsat" if all_unsat else "incomplete",
        "verified_unsat": all_unsat,
        "orbits": orbit_results,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _z3_3d1c_positive_control(timeout_ms: int = 8000) -> Dict[str, Any]:
    """Positive control: verify Z3 finds SAT for (3d+1c+1o, t=4) in S_16 (known Theorem 2B break)."""
    t0 = time.perf_counter()
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    N = 16
    U1_fixed = [0, 3, 13, 8, 14, 11, 2, 1, 15, 10, 4, 7, 6, 5, 12, 9]
    U0 = [0, 1, 6, 7, 10, 11, 12, 13]
    U2 = [z3.BitVec(f"pc_U2_{i}", 4) for i in range(N)]
    U3 = [z3.BitVec(f"pc_U3_{i}", 4) for i in range(N)]
    Vend = [z3.BitVec(f"pc_V_{i}", 4) for i in range(8)]
    solver.add(z3.Distinct(*U2), z3.Distinct(*U3), z3.Distinct(*Vend))
    g = [z3.Bool(f"pc_g_{i}") for i in range(8)]
    h1 = [z3.Bool(f"pc_h1_{i}") for i in range(N)]
    h2 = [z3.Bool(f"pc_h2_{i}") for i in range(N)]
    h3 = [z3.Bool(f"pc_h3_{i}") for i in range(N)]

    def lut_bv(arr: List[z3.BitVecRef], idx: z3.BitVecRef) -> z3.BitVecRef:
        e = arr[0]
        for k in range(1, N):
            e = z3.If(idx == k, arr[k], e)
        return e

    def lut_b(arr: List[z3.BoolRef], idx: z3.BitVecRef) -> z3.BoolRef:
        e = arr[0]
        for k in range(1, N):
            e = z3.If(idx == k, arr[k], e)
        return e

    for r in range(8):
        for x in range(8):
            s1 = U0[r] ^ x
            s2 = U1_fixed[s1] ^ x
            s3 = U2[s2] ^ z3.BitVecVal(x, 4)
            s4 = lut_bv(U3, s3) ^ z3.BitVecVal(x, 4)
            solver.add(s4 == Vend[r])
            o = z3.Xor(z3.Xor(g[r], h1[s1]), z3.Xor(h2[s2], lut_b(h3, s3)))
            solver.add(o == (x == 7))

    res = solver.check()
    return {
        "regime": "3d+1c+1o_t4_S16_positive_control",
        "status": str(res),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "verified_sat": str(res) == "sat",
    }


def _mobius_anf_degree(tt_bits: Sequence[int], n_bits: int) -> int:
    """Exact F_2 Mobius transform of truth table tt_bits[0..2^n-1] -> exact algebraic degree."""
    N = 1 << n_bits
    a = list(tt_bits)
    for i in range(n_bits):
        bit = 1 << i
        for mask in range(N):
            if mask & bit:
                a[mask] ^= a[mask ^ bit]
    max_deg = -1
    for mask, coeff in enumerate(a):
        if coeff:
            d = mask.bit_count()
            if d > max_deg:
                max_deg = d
    return max_deg


def _eval_exact_readout_subspace_degree(u1: Sequence[int], u2: Sequence[int], xs: Sequence[int], n_x_bits: int) -> Dict[str, Any]:
    """Compute EXACT GF(2) subspace of ALL computable functions f(x) and exact max ANF degree via Mobius transform.

    A readout tuple w = (g, h1, h2, h3) in F_2^{64} computes an r-independent function f(x) iff:
      for every x in xs and every r in 1..15:
        out(w; r, x) ^ out(w; 0, x) == 0.
    The nullspace of these linear constraints gives an exact basis of valid w; evaluating out(w; 0, x)
    on every basis vector yields a spanning set of ALL computable functions f: F_2^{n_x_bits} -> F_2!
    Over F_2, max_{f in span(B)} deg(ANF(f)) == max_{b in B} deg(ANF(b)) (100% EXACT!).
    """
    n_vars = 64

    def row_mask(r: int, xv: int) -> int:
        s1 = r ^ xv
        s2 = u1[s1] ^ xv
        s3 = u2[s2] ^ xv
        return (1 << r) | (1 << (16 + s1)) | (1 << (32 + s2)) | (1 << (48 + s3))

    # Build RREF of r-invariance constraints: row(r, x) ^ row(0, x) = 0
    piv: Dict[int, int] = {}
    for xv in xs:
        r0 = row_mask(0, xv)
        for r in range(1, 16):
            v = row_mask(r, xv) ^ r0
            while v:
                msb = v.bit_length() - 1
                if msb in piv:
                    v ^= piv[msb]
                else:
                    piv[msb] = v
                    break

    # Back-substitute pivots into RREF
    piv_cols = sorted(piv.keys())
    for c in piv_cols:
        row = piv[c]
        for c2 in piv_cols:
            if c2 < c and ((row >> c2) & 1):
                row ^= piv[c2]
        piv[c] = row

    free_cols = [c for c in range(n_vars) if c not in piv]
    # Extract nullspace basis vectors w and map each to truth table f(x) = out(w; 0, x)
    r0_masks = [row_mask(0, xv) for xv in xs]
    fn_piv: Dict[int, int] = {}
    max_anf_deg = -1
    top_and_solvable = False
    for fc in free_cols:
        w = 1 << fc
        for pc, prow in piv.items():
            if (prow >> fc) & 1:
                w |= 1 << pc
        tt = [((w & m).bit_count() & 1) for m in r0_masks]
        # Reduce into basis of computable functions f(x)
        f_int = 0
        for idx, b in enumerate(tt):
            if b:
                f_int |= 1 << idx
        tmp = f_int
        while tmp:
            lsb = (tmp & -tmp).bit_length() - 1
            if lsb in fn_piv:
                tmp ^= fn_piv[lsb]
            else:
                fn_piv[lsb] = tmp
                break
        deg = _mobius_anf_degree(tt, n_x_bits)
        if deg > max_anf_deg:
            max_anf_deg = deg
        if deg == n_x_bits:
            top_and_solvable = True

    return {
        "computable_fn_subspace_dim": len(fn_piv),
        "exact_max_anf_degree": max_anf_deg,
        "top_and_solvable": top_and_solvable,
    }


def _z3_coset_affine_s16_witness_audit(mode: str, n_samples: int = 8, timeout_ms: int = 12000) -> Dict[str, Any]:
    """Find genuinely NON-AFFINE coset-affine restoring S_16 circuits via Z3 and measure exact GF(2) degree span."""
    t0 = time.perf_counter()
    s = z3.Solver()
    s.set("timeout", timeout_ms)

    def mk_ca(name: str, has_b0: bool = True):
        w = [z3.Bool(f"{mode}_{name}_w_{i}") for i in range(4)]
        A0 = [[z3.Bool(f"{mode}_{name}_a0_{o}_{i}") for i in range(4)] for o in range(4)]
        A1 = [[z3.Bool(f"{mode}_{name}_a1_{o}_{i}") for i in range(4)] for o in range(4)]
        b0 = [z3.Bool(f"{mode}_{name}_b0_{o}") if has_b0 else z3.BoolVal(False) for o in range(4)]
        b1 = [z3.Bool(f"{mode}_{name}_b1_{o}") for o in range(4)]

        def apply_bits(xb: List[z3.BoolRef]) -> List[z3.BoolRef]:
            p = z3.BoolVal(False)
            for i in range(4):
                p = z3.Xor(p, z3.And(w[i], xb[i]))
            out = []
            for o in range(4):
                e0, e1 = b0[o], b1[o]
                for i in range(4):
                    e0 = z3.Xor(e0, z3.And(A0[o][i], xb[i]))
                    e1 = z3.Xor(e1, z3.And(A1[o][i], xb[i]))
                out.append(z3.If(p, e1, e0))
            return out

        imgs = []
        for x in range(16):
            ob = apply_bits([z3.BoolVal(bool((x >> i) & 1)) for i in range(4)])
            imgs.append(z3.Concat(*[z3.If(ob[3 - k], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for k in range(4)]))
        s.add(z3.Distinct(*imgs))
        return apply_bits, imgs

    U1, U1_i = mk_ca("U1", False)  # WLOG U1(0)=0 via s2 translation
    U2, U2_i = mk_ca("U2", False)  # WLOG U2(0)=0 via s3 translation
    U3, U3_i = mk_ca("U3", True)   # U3(0) FREE -> V completely unconstrained!

    def to_bv(bits: List[z3.BoolRef]) -> z3.BitVecRef:
        return z3.Concat(*[z3.If(bits[3 - k], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for k in range(4)])

    def xor_c(bits: List[z3.BoolRef], c: int) -> List[z3.BoolRef]:
        return [z3.Not(bits[i]) if ((c >> i) & 1) else bits[i] for i in range(4)]

    xs = list(range(16)) if mode == "4d0c" else [x | 8 for x in range(8)]
    n_x_bits = 4 if mode == "4d0c" else 3
    for r in range(16):
        rb = [z3.BoolVal(bool((r >> i) & 1)) for i in range(4)]

        def traj(xv: int) -> List[z3.BoolRef]:
            s1 = xor_c(rb, xv)
            s2 = xor_c(U1(s1), xv)
            s3 = xor_c(U2(s2), xv)
            return xor_c(U3(s3), xv)

        v_bv = to_bv(traj(xs[0]))
        for xv in xs[1:]:
            s.add(to_bv(traj(xv)) == v_bv)

    def is_aff(U_fn) -> z3.BoolRef:
        eqs = []
        z0 = U_fn([z3.BoolVal(False)] * 4)
        for a in range(1, 16):
            ua = U_fn([z3.BoolVal(bool((a >> i) & 1)) for i in range(4)])
            for b in range(a + 1, 16):
                ub = U_fn([z3.BoolVal(bool((b >> i) & 1)) for i in range(4)])
                uab = U_fn([z3.BoolVal(bool(((a ^ b) >> i) & 1)) for i in range(4)])
                for o in range(4):
                    eqs.append(uab[o] == z3.Xor(z3.Xor(ua[o], ub[o]), z0[o]))
        return z3.And(*eqs)

    s.add(z3.Not(z3.And(is_aff(U1), is_aff(U2), is_aff(U3))))

    witnesses: List[Dict[str, Any]] = []
    stop_reason = "completed_target_samples"
    for k in range(n_samples):
        res = s.check()
        if res != z3.sat:
            stop_reason = str(res)
            break
        m = s.model()
        u1 = [m.evaluate(v, model_completion=True).as_long() for v in U1_i]
        u2 = [m.evaluate(v, model_completion=True).as_long() for v in U2_i]
        u3 = [m.evaluate(v, model_completion=True).as_long() for v in U3_i]
        if len(set(u1)) != 16 or len(set(u2)) != 16 or len(set(u3)) != 16:
            raise RuntimeError("Non-bijective witness returned by Z3")
        for r in range(16):
            v0 = u3[u2[u1[r ^ xs[0]] ^ xs[0]] ^ xs[0]] ^ xs[0]
            for xv in xs[1:]:
                if (u3[u2[u1[r ^ xv] ^ xv] ^ xv] ^ xv) != v0:
                    raise RuntimeError("Restoration failed on Z3 witness")
        span = _eval_exact_readout_subspace_degree(u1, u2, xs, n_x_bits)
        witnesses.append({"sample": k, "u1": u1, "u2": u2, "u3": u3, **span})
        s.add(z3.Or(
            *[U1_i[i] != u1[i] for i in range(16)],
            *[U2_i[i] != u2[i] for i in range(16)],
            *[U3_i[i] != u3[i] for i in range(16)],
        ))

    if len(witnesses) != n_samples:
        raise RuntimeError(f"Expected {n_samples} distinct witnesses in {mode}, got {len(witnesses)} ({stop_reason})")

    return {
        "regime": f"{mode}_t4_non_affine_coset_affine_S16",
        "scope_note": "full_4bit_x" if mode == "4d0c" else "peeled_xhi1_3bit_xlo_slice_only",
        "non_affine_restoring_exists": True,
        "distinct_non_affine_witnesses_audited": len(witnesses),
        "stop_reason": stop_reason,
        "any_top_and_solvable": any(w["top_and_solvable"] for w in witnesses),
        "exact_max_subspace_anf_degree_observed": max(w["exact_max_anf_degree"] for w in witnesses),
        "subspace_dims_observed": [w["computable_fn_subspace_dim"] for w in witnesses],
        "exhaustive_all_s16_status": "OPEN_NOT_EXHAUSTIVELY_CLOSED",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "sample0": witnesses[0],
    }


def _build_hpr_vs_b3_table() -> List[Dict[str, Any]]:
    """Exact quantitative trade-off across TreeEval bit-width b = 3, 6, 9, 12 (N = 2^{2b} inputs)."""
    rows: List[Dict[str, Any]] = []
    for b in (3, 6, 9, 12):
        s_in = 2 * b
        N = 1 << s_in
        m_thm6 = 3
        while m_thm6 * (m_thm6 - 1) < s_in:
            m_thm6 += 1
        thm6_dirty = m_thm6 * (m_thm6 - 1)
        thm6_clean = m_thm6 * (m_thm6 - 2)
        thm6_t_per_bit = m_thm6 + 1
        agl_t_same_space = m_thm6 + 2

        if b == 3:
            z6_cells, z6_dirty, z6_calls, z6_rom = 11, 33, 4, 2376
            z30_cells, z30_dirty, z30_calls, z30_rom = 6, 30, 12, 4205
            mv_note = "exact_verified_code"
        else:
            h3 = 2
            while math.comb(h3, 2) < (N // 2):
                h3 += 1
            z6_cells = 2 + h3
            z6_dirty = z6_cells * 3
            z6_calls = 4
            z6_rom = 2 * N * z6_dirty
            h3_30 = 2
            while math.comb(h3_30, 2) < (1 << (b - 1)):
                h3_30 += 1
            h5_30 = 4
            while math.comb(h5_30, 4) < (1 << b):
                h5_30 += 1
            z30_cells = max(2, h3_30, h5_30) + 1
            z30_dirty = z30_cells * 5
            z30_calls = 12
            z30_rom = 2 * N * z30_dirty
            mv_note = "explicit_crt_construction_upper_bound"

        rows.append({
            "b": b,
            "s_in_bits": s_in,
            "N_states": N,
            "thm6_nonlinear": {
                "m": m_thm6,
                "dirty_bits": thm6_dirty,
                "clean_bits": thm6_clean,
                "total_state_bits": thm6_dirty + thm6_clean,
                "t_calls_per_bit": thm6_t_per_bit,
                "t_calls_full_node": thm6_t_per_bit * b,
                "agl_t_min_same_space": agl_t_same_space,
                "fixed_rom_bits": 0,
                "field_arith": "GF(2)_XOR_AND_only",
            },
            "hpr26_z6": {
                "cells": z6_cells,
                "encoded_dirty_bits": z6_dirty,
                "exact_group_log2_bits": round(z6_cells * math.log2(6), 2),
                "t_calls_full_node": z6_calls,
                "rom_bits_est": z6_rom,
                "field_arith": "F_7",
            },
            "hpr26_z30": {
                "cells": z30_cells,
                "encoded_dirty_bits": z30_dirty,
                "exact_group_log2_bits": round(z30_cells * math.log2(30), 2),
                "t_calls_full_node": z30_calls,
                "rom_bits_est": z30_rom,
                "field_arith": "F_31",
            },
            "dirty_ratio_z6_over_thm6": round(z6_dirty / thm6_dirty, 2),
            "dirty_ratio_z30_over_thm6": round(z30_dirty / thm6_dirty, 2),
            "mv_note": mv_note,
        })
    return rows


def main() -> int:
    t0 = time.perf_counter()

    r_self = subprocess.run(
        [sys.executable, "-B", "-W", "error", str(CAND)],
        capture_output=True, text=True, check=True,
    )
    self_json = json.loads(r_self.stdout)
    if self_json["b3_exact_64"] != 64 or not self_json["omit_uncompute_caught"] or self_json["force_p1_corrupts_count"] <= 0:
        raise RuntimeError(f"B_3 standalone check failed: {self_json}")

    r_h = subprocess.run(
        [sys.executable, "-B", "-W", "error", str(HARNESS), str(CAND)],
        capture_output=True, text=True, check=True,
    )
    harness_out = r_h.stdout
    jstart = harness_out.find("{")
    harness_json = json.loads(harness_out[jstart:]) if jstart >= 0 else None
    if not harness_json or harness_json.get("overall_verdict") != "PRUNED" or harness_json["results"][0]["verdict"] != "PRUNED_LINEAR_HEIGHT_STACK":
        raise RuntimeError(f"Unexpected harness output: {harness_out[:400]}")

    z3_pos = _z3_3d1c_positive_control(timeout_ms=8000)
    if not z3_pos["verified_sat"]:
        raise RuntimeError(f"Positive control failed: {z3_pos}")

    z3_3d0c = _z3_all_s8_3d0c_t4(timeout_ms=20000)
    if not z3_3d0c["verified_unsat"]:
        raise RuntimeError(f"3d+0c unconditional ALL-S_8 expected unsat, got {z3_3d0c}")

    ca_4d0c = _z3_coset_affine_s16_witness_audit("4d0c", n_samples=8, timeout_ms=12000)
    ca_4d1c = _z3_coset_affine_s16_witness_audit("4d1c", n_samples=8, timeout_ms=12000)

    table = _build_hpr_vs_b3_table()

    report = {
        "wave": "53B",
        "title": "C-Wall 3 Nonlinear B_3 TreeEval Plugin + Unconditional Z3/GF(2) Mobius t=4 Frontier Audit + HPR26 Trade-Off",
        "research_gate": "diagnostic wave 53b nonlinear treeeval and z3 frontier audit",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "b3_standalone": self_json,
        "core_wall2_harness": harness_json,
        "z3_frontier_audit": {
            "positive_control_3d1c_s16": z3_pos,
            "all_s8_3d0c_t4_and3_unconditional": z3_3d0c,
            "coset_affine_s16_4d0c_t4": ca_4d0c,
            "coset_affine_s16_4d1c_t4": ca_4d1c,
        },
        "hpr26_vs_thm6_tradeoff": table,
        "all_passed": True,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": True,
        "elapsed_s": report["elapsed_s"],
        "b3_standalone": self_json,
        "harness_verdict": harness_json["overall_verdict"],
        "harness_target_verdict": harness_json["results"][0]["verdict"],
        "z3_positive_control": z3_pos["status"],
        "z3_3d0c_s8_unconditional": z3_3d0c,
        "ca_4d0c": {k: v for k, v in ca_4d0c.items() if k != "sample0"},
        "ca_4d1c": {k: v for k, v in ca_4d1c.items() if k != "sample0"},
        "b3_vs_hpr_at_b3": table[0],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
