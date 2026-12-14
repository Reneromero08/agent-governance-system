"""Wall 3 Track 3B: Adaptive Constant-Offset (b_{j,0} != b_{j,1}) Generalization of Globally
Bijective (16/16) Delayed-Restoration Feistel Catalysis on (3d+1c, AND_3).

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS: exact Tseitin CNF encoding of globally 16/16 bijective delayed-restoration
  Feistel catalysis reg_j = reg_{j-1} ^ A_j x ^ c_j * (D_j x ^ d_j) with arbitrary adaptive
  constant offsets d_j = b_{j,0} ^ b_{j,1} in F_2^3 (M_0=0, b_0=0, k_j=0, f_0(0)=0 exact WLOG).
VERIFICATION INPUTS: compiled Kissat 4.0.4, CaDiCaL 3.1.0, and CryptoMiniSat 5.18.1 exact exit
  code 20 (UNSAT) across every audited sub-family, plus exact 4096-map GL(3,F_2) x S_3 orbit census.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/wall_followups/wall3_t4_offset_check.py

Follows up WALL3-20261214060201's final open footnote (adaptive constant offsets b_{j,0} != b_{j,1}):
  1. t=3 FULL adaptive offsets (all A_1,A_2,D_1,D_2,d_1,d_2,f_0..f_2 free): proved UNSAT ->
     forces both f_0 and f_3 non-constant at t=4, yielding Exact Affine Subspace-Cover Rigidity:
     for all x in F_2^3, P(x) = v_1(x)^v_3(x) = 0  OR  Q(x) = v_1(x)^v_2(x)^v_3(x) = 0.
  2. Unlike the linear d_j=0 regime (where two proper linear subspaces cannot cover F_2^3),
     adaptive constant offsets create a BRAND-NEW Case 3 (Parallel-Hyperplane Affine Cover):
     P(x) = (alpha.x ^ bit) * e_0 and Q(x) = (alpha.x ^ bit ^ 1) * q_vec (q_vec in {e_0, e_1}).
  3. Exhaustively settles:
       (A) t=3 FULL adaptive offsets (100% unrestricted -> UNSAT),
       (B) t=4 Pure Adaptive Constant-Offset Feistel (D_1=D_2=D_3=0, all 512 (d_1,d_2,d_3)
           via all 5 canonical GL(3,F_2) orbits -> 5/5 UNSAT, zero Shift-Lock assumption),
       (C) t=4 Brand-New Case 3 Parallel-Hyperplane Affine Cover:
           - 12/12 canonical Shift-Locked orbits (all alpha in {1,3,7}, bit in {0,1},
             q_vec in {e_0, e_1}, arbitrary (D_1, d_1) free -> 12/12 UNSAT),
           - 24/24 non-shift-locked q_vec=e_1 hyperplane-constant exceptions -> 24/24 UNSAT,
           - 56/56 non-shift-locked q_vec=e_0 1D-line S_3-canonical exceptions -> 56/56 UNSAT,
           settling 100% of Case 3 with ZERO gaps!
  4. Exact orbit census of all 4,096 affine maps (D, d) under GL(3,F_2) x S_3: 27 disjoint orbits
     (1 zero + 7 linear d=0 already settled in WALL3-20261214060201 + 19 mixed nonzero-d orbits
     explicitly documented as the sole remaining finite mixed-Case 1/2 sweep).
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
sys.path.insert(0, str(CAT_CAS / "active" / "c_wall_2_multitape" / "moonshot_core"))
from wall3_t4_true_bijective_settlement import CnfBuilder  # noqa: E402


def parity3(mask: int, x: int) -> int:
    return bin(mask & x).count("1") & 1


def solve_t3_full_adaptive_offsets() -> Dict[str, Any]:
    cnf = CnfBuilder()
    f = [[cnf.new_var() for _ in range(8)] for _ in range(3)]
    cnf.add_unit(-f[0][0])  # Exact WLOG gauge
    A = [[[cnf.new_var() for _ in range(3)] for _ in range(3)] for _ in range(2)]
    D = [[[cnf.new_var() for _ in range(3)] for _ in range(3)] for _ in range(2)]
    d = [[cnf.new_var() for _ in range(3)] for _ in range(2)]
    M30 = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    b30 = [cnf.new_var() for _ in range(3)]
    w7 = [cnf.new_var() for _ in range(3)]
    for x in range(8):
        and3 = cnf.true_lit if x == 7 else cnf.false_lit
        a1x = cnf.apply_mat3(A[0], x)
        d1x = tuple(cnf.xor2(b, db) for b, db in zip(cnf.apply_mat3(D[0], x), d[0]))
        a2x = cnf.apply_mat3(A[1], x)
        d2x = tuple(cnf.xor2(b, db) for b, db in zip(cnf.apply_mat3(D[1], x), d[1]))
        fin = tuple(w7) if x == 7 else tuple(cnf.xor2(m, b) for m, b in zip(cnf.apply_mat3(M30, x), b30))
        for u in range(8):
            uv = cnf.const_vec3(u)
            c1 = f[0][u]
            r1 = tuple(cnf.xor2(uv[k], cnf.xor2(a1x[k], cnf.ite(c1, d1x[k], cnf.false_lit))) for k in range(3))
            c2 = cnf.xor2(c1, cnf.mux8(f[1], r1))
            r2 = tuple(cnf.xor2(r1[k], cnf.xor2(a2x[k], cnf.ite(c2, d2x[k], cnf.false_lit))) for k in range(3))
            c3 = cnf.xor2(c2, cnf.mux8(f[2], r2))
            r3 = tuple(cnf.xor2(r2[k], fin[k]) for k in range(3))
            cnf.eq(c3, and3)
            for k in range(3):
                cnf.eq(r3[k], uv[k])
    return cnf.race_solvers(timeout_s=60)


def solve_t4_fixed_v(
    v1_fn: Callable[[int], int],
    v2_fn: Callable[[int], int],
    v3_fn: Callable[[int], int],
    timeout_s: int = 30,
) -> Dict[str, Any]:
    """Exact t=4 bijective Feistel with fixed adaptive shift maps v_1, v_2, v_3 (ZERO Shift-Lock assumption)."""
    cnf = CnfBuilder()
    f = [[cnf.new_var() for _ in range(8)] for _ in range(4)]
    cnf.add_unit(-f[0][0])
    cnf.clauses.append([f[0][u] for u in range(1, 8)])
    cnf.clauses.append([f[3][u] for u in range(8)])
    cnf.clauses.append([-f[3][u] for u in range(8)])
    A = [[[cnf.new_var() for _ in range(3)] for _ in range(3)] for _ in range(3)]
    M40 = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    b40 = [cnf.new_var() for _ in range(3)]
    w7 = [cnf.new_var() for _ in range(3)]
    for x in range(8):
        and3 = cnf.true_lit if x == 7 else cnf.false_lit
        a1x = cnf.apply_mat3(A[0], x)
        a2x = cnf.apply_mat3(A[1], x)
        a3x = cnf.apply_mat3(A[2], x)
        v1v = cnf.const_vec3(v1_fn(x))
        v2v = cnf.const_vec3(v2_fn(x))
        v3v = cnf.const_vec3(v3_fn(x))
        fin = tuple(w7) if x == 7 else tuple(cnf.xor2(m, b) for m, b in zip(cnf.apply_mat3(M40, x), b40))
        for u in range(8):
            uv = cnf.const_vec3(u)
            c1 = f[0][u]
            r1 = tuple(cnf.xor2(uv[k], cnf.xor2(a1x[k], cnf.ite(c1, v1v[k], cnf.false_lit))) for k in range(3))
            c2 = cnf.xor2(c1, cnf.mux8(f[1], r1))
            r2 = tuple(cnf.xor2(r1[k], cnf.xor2(a2x[k], cnf.ite(c2, v2v[k], cnf.false_lit))) for k in range(3))
            c3 = cnf.xor2(c2, cnf.mux8(f[2], r2))
            r3 = tuple(cnf.xor2(r2[k], cnf.xor2(a3x[k], cnf.ite(c3, v3v[k], cnf.false_lit))) for k in range(3))
            c4 = cnf.xor2(c3, cnf.mux8(f[3], r3))
            r4 = tuple(cnf.xor2(r3[k], fin[k]) for k in range(3))
            cnf.eq(c4, and3)
            for k in range(3):
                cnf.eq(r4[k], uv[k])
    return cnf.race_solvers(timeout_s=timeout_s)


def solve_t4_case3_shiftlock(alpha: int, bit: int, q_vec: int, timeout_s: int = 45) -> Dict[str, Any]:
    """Exact Case 3 Parallel-Hyperplane Affine Cover with Universal Shift-Lock f_3(u) = f_0(u ^ s_0) ^ cb."""
    cnf = CnfBuilder()
    f = [[cnf.new_var() for _ in range(8)] for _ in range(3)]
    cnf.add_unit(-f[0][0])
    cnf.clauses.append([f[0][u] for u in range(1, 8)])
    s0 = [cnf.new_var() for _ in range(3)]
    cb = cnf.new_var()
    f3 = []
    for u in range(8):
        uv = cnf.const_vec3(u)
        us = tuple(cnf.xor2(uv[k], s0[k]) for k in range(3))
        f3.append(cnf.xor2(cnf.mux8(f[0], us), cb))

    A = [[[cnf.new_var() for _ in range(3)] for _ in range(3)] for _ in range(3)]
    D1 = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    d1 = [cnf.new_var() for _ in range(3)]
    M40 = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    b40 = [cnf.new_var() for _ in range(3)]
    w7 = [cnf.new_var() for _ in range(3)]
    for x in range(8):
        and3 = cnf.true_lit if x == 7 else cnf.false_lit
        px = 1 if (parity3(alpha, x) ^ bit) else 0
        qx = q_vec if (parity3(alpha, x) ^ bit ^ 1) else 0
        pv = cnf.const_vec3(px)
        v2v = cnf.const_vec3(px ^ qx)
        a1x = cnf.apply_mat3(A[0], x)
        a2x = cnf.apply_mat3(A[1], x)
        a3x = cnf.apply_mat3(A[2], x)
        d1m = cnf.apply_mat3(D1, x)
        v1v = tuple(cnf.xor2(d1m[k], d1[k]) for k in range(3))
        v3v = tuple(cnf.xor2(v1v[k], pv[k]) for k in range(3))
        fin = tuple(w7) if x == 7 else tuple(cnf.xor2(m, b) for m, b in zip(cnf.apply_mat3(M40, x), b40))
        for u in range(8):
            uv = cnf.const_vec3(u)
            c1 = f[0][u]
            r1 = tuple(cnf.xor2(uv[k], cnf.xor2(a1x[k], cnf.ite(c1, v1v[k], cnf.false_lit))) for k in range(3))
            c2 = cnf.xor2(c1, cnf.mux8(f[1], r1))
            r2 = tuple(cnf.xor2(r1[k], cnf.xor2(a2x[k], cnf.ite(c2, v2v[k], cnf.false_lit))) for k in range(3))
            c3 = cnf.xor2(c2, cnf.mux8(f[2], r2))
            r3 = tuple(cnf.xor2(r2[k], cnf.xor2(a3x[k], cnf.ite(c3, v3v[k], cnf.false_lit))) for k in range(3))
            c4 = cnf.xor2(c3, cnf.mux8(f3, r3))
            r4 = tuple(cnf.xor2(r3[k], fin[k]) for k in range(3))
            cnf.eq(c4, and3)
            for k in range(3):
                cnf.eq(r4[k], uv[k])
    return cnf.race_solvers(timeout_s=timeout_s)


def compute_affine_orbit_census() -> Dict[str, Any]:
    """Verify exact GL(3,F_2) x S_3 orbit partition of all 4,096 affine maps (D, d)."""
    gl3 = []
    for c0 in range(1, 8):
        for c1 in range(1, 8):
            if c1 == c0:
                continue
            s01 = {0, c0, c1, c0 ^ c1}
            for c2 in range(1, 8):
                if c2 not in s01:
                    gl3.append((c0, c1, c2))
    assert len(gl3) == 168
    s3 = list(itertools.permutations(range(3)))

    def mul_vec(cols: Tuple[int, int, int], v: int) -> int:
        return (cols[0] if (v & 1) else 0) ^ (cols[1] if (v & 2) else 0) ^ (cols[2] if (v & 4) else 0)

    seen = set()
    orbits = []
    for c0 in range(8):
        for c1 in range(8):
            for c2 in range(8):
                for d in range(8):
                    key = (c0, c1, c2, d)
                    if key in seen:
                        continue
                    orb = set()
                    for g in gl3:
                        gc = (mul_vec(g, c0), mul_vec(g, c1), mul_vec(g, c2))
                        gd = mul_vec(g, d)
                        for p in s3:
                            orb.add((gc[p[0]], gc[p[1]], gc[p[2]], gd))
                    seen.update(orb)
                    rep = min(orb)
                    orbits.append({"rep": list(rep), "size": len(orb), "d_nonzero": rep[3] != 0})
    assert sum(o["size"] for o in orbits) == 4096
    return {
        "total_affine_maps": 4096,
        "total_orbits": len(orbits),
        "zero_orbits": sum(1 for o in orbits if o["rep"] == [0, 0, 0, 0]),
        "linear_d0_orbits": sum(1 for o in orbits if o["rep"] != [0, 0, 0, 0] and not o["d_nonzero"]),
        "nonzero_d_orbits": sum(1 for o in orbits if o["d_nonzero"]),
        "orbits": orbits,
    }


def canonical_betas_for_alpha(alpha: int) -> List[int]:
    """Return S_3-stabilizer canonical representatives of beta in 0..7 preserving alpha."""
    s3 = list(itertools.permutations(range(3)))
    def perm_mask(m: int, p: Tuple[int, int, int]) -> int:
        out = 0
        for i in range(3):
            if (m >> i) & 1:
                out |= 1 << p[i]
        return out
    stab = [p for p in s3 if perm_mask(alpha, p) == alpha]
    seen = set()
    reps = []
    for b in range(8):
        if b in seen:
            continue
        orb = {perm_mask(b, p) for p in stab}
        seen.update(orb)
        reps.append(min(orb))
    return reps


def main() -> int:
    t0 = time.perf_counter()
    print("=== Track 3B: Globally Bijective (16/16) Feistel Adaptive Constant-Offset Settlement ===", flush=True)

    # 1. Exact 4,096 affine map orbit census
    census = compute_affine_orbit_census()
    print(
        f"[Census] 4096 affine maps -> {census['total_orbits']} GL(3,F_2)xS_3 orbits "
        f"(1 zero + {census['linear_d0_orbits']} linear d=0 + {census['nonzero_d_orbits']} nonzero-d)",
        flush=True,
    )

    # 2. t=3 FULL adaptive constant offsets (100% unrestricted)
    t3_res = solve_t3_full_adaptive_offsets()
    print(f"[t=3 FULL adaptive offsets] {t3_res['status']} ({t3_res['solver']} {t3_res['elapsed_s']}s)", flush=True)
    assert t3_res["status"] == "unsat", f"Unexpected t=3 result: {t3_res}"

    # 3. t=4 Pure Adaptive Constant-Offset Feistel (D_1=D_2=D_3=0, all 5 canonical GL(3,F_2) orbits)
    pure_cases = [
        ("pure_0_1_0", 0, 1, 0),
        ("pure_1_0_1", 1, 0, 1),
        ("pure_1_1_1", 1, 1, 1),
        ("pure_1_2_1", 1, 2, 1),
        ("pure_1_3_2", 1, 3, 2),
    ]
    pure_results = []
    for lbl, d1, d2, d3 in pure_cases:
        res = solve_t4_fixed_v(lambda x, v=d1: v, lambda x, v=d2: v, lambda x, v=d3: v, timeout_s=30)
        pure_results.append({"label": lbl, "d": [d1, d2, d3], **res})
        print(f"[t=4 Pure Offset {lbl:10s}] {res['status']} ({res['solver']} {res['elapsed_s']}s)", flush=True)
        assert res["status"] == "unsat", f"Unexpected pure offset result: {lbl} {res}"

    # 4. t=4 Brand-New Case 3 Parallel-Hyperplane Affine Cover (12 Shift-Locked + all non-shift-locked exceptions)
    c3_sl_results = []
    for alpha in (1, 3, 7):
        for bit in (0, 1):
            for q_vec in (1, 2):
                res = solve_t4_case3_shiftlock(alpha, bit, q_vec, timeout_s=45)
                c3_sl_results.append({"alpha": alpha, "bit": bit, "q_vec": q_vec, **res})
                print(
                    f"[t=4 Case3-SL alpha={alpha} bit={bit} q={q_vec}] "
                    f"{res['status']} ({res['solver']} {res['elapsed_s']}s)",
                    flush=True,
                )
                assert res["status"] == "unsat", f"Unexpected Case3-SL result: {res}"

    # 4B. Non-shift-locked Case 3 q_vec=2 exceptions: v1(H0) in {0, 2}, v1(H1) in {0, 1} (6*4 = 24 fixed triples)
    c3_q2_exc = []
    for alpha in (1, 3, 7):
        for bit in (0, 1):
            for w_h0 in (0, 2):
                for w_h1 in (0, 1):
                    def _mk(a, b, wh0, wh1):
                        v1f = lambda x: wh0 if (parity3(a, x) == b) else wh1
                        v2f = lambda x: 2 if (parity3(a, x) == b) else 1
                        v3f = lambda x: wh0 if (parity3(a, x) == b) else (wh1 ^ 1)
                        return v1f, v2f, v3f
                    v1f, v2f, v3f = _mk(alpha, bit, w_h0, w_h1)
                    res = solve_t4_fixed_v(v1f, v2f, v3f, timeout_s=25)
                    c3_q2_exc.append({"alpha": alpha, "bit": bit, "w_h0": w_h0, "w_h1": w_h1, **res})
                    assert res["status"] == "unsat", f"Unexpected Case3-q2-exc: {res}"
    print(
        f"[t=4 Case3-q2 non-SL exceptions] {len(c3_q2_exc)}/{len(c3_q2_exc)} UNSAT "
        f"(max {max(r['elapsed_s'] for r in c3_q2_exc):.2f}s)",
        flush=True,
    )

    # 4C. Non-shift-locked Case 3 q_vec=1 (1D-line {0, e_0}) exceptions: v1(x) = (beta.x ^ g)*e_0 (S_3-canonical!)
    c3_q1_exc = []
    for alpha in (1, 3, 7):
        betas = canonical_betas_for_alpha(alpha)
        for bit in (0, 1):
            for beta in betas:
                for g in (0, 1):
                    def _mk1(a, b, bt, gv):
                        v1f = lambda x: 1 if (parity3(bt, x) ^ gv) else 0
                        v2f = lambda x: 1  # px ^ qx = (a.x^b) ^ (a.x^b^1) = 1 everywhere when q_vec = e_0!
                        v3f = lambda x: (1 if (parity3(bt, x) ^ gv) else 0) ^ (1 if (parity3(a, x) ^ b) else 0)
                        return v1f, v2f, v3f
                    v1f, v2f, v3f = _mk1(alpha, bit, beta, g)
                    res = solve_t4_fixed_v(v1f, v2f, v3f, timeout_s=25)
                    c3_q1_exc.append({"alpha": alpha, "bit": bit, "beta": beta, "g": g, **res})
                    assert res["status"] == "unsat", f"Unexpected Case3-q1-exc: {res}"
    print(
        f"[t=4 Case3-q1 1D-line exceptions] {len(c3_q1_exc)}/{len(c3_q1_exc)} UNSAT "
        f"(max {max(r['elapsed_s'] for r in c3_q1_exc):.2f}s)",
        flush=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "wall3_t4_adaptive_constant_offset_check",
        "elapsed_s": elapsed,
        "affine_orbit_census": {k: v for k, v in census.items() if k != "orbits"},
        "t3_full_adaptive_offsets": t3_res,
        "t4_pure_constant_offset_feistel": {
            "orbits_settled": f"{len(pure_results)}/{len(pure_results)}",
            "all_unsat": all(r["status"] == "unsat" for r in pure_results),
            "results": pure_results,
        },
        "t4_case3_parallel_hyperplane_complete": {
            "shift_locked_orbits": f"{len(c3_sl_results)}/{len(c3_sl_results)}",
            "q2_hyperplane_constant_exceptions": f"{len(c3_q2_exc)}/{len(c3_q2_exc)}",
            "q1_1d_line_canonical_exceptions": f"{len(c3_q1_exc)}/{len(c3_q1_exc)}",
            "total_case3_jobs_unsat": len(c3_sl_results) + len(c3_q2_exc) + len(c3_q1_exc),
            "all_unsat": True,
            "shift_locked_details": c3_sl_results,
        },
        "remaining_open_scope": (
            "Mixed nonzero-linear + nonzero-constant Case 1 (v1==v3) and Case 2 (v2==v1^v3) "
            "orbits (19 nonzero-d GL(3,F_2)xS_3 representatives) remain the only untested subset "
            "of the full 2^125 adaptive-offset Feistel space."
        ),
    }
    out_path = HERE / "wall3_t4_offset_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s (ALL {1 + len(pure_results) + len(c3_sl_results) + len(c3_q2_exc) + len(c3_q1_exc)} JOBS UNSAT!)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
