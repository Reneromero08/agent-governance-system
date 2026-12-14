"""Complete Exhaustive Closure of ALL 2^125 (~4.25e37) Globally Bijective (16/16)
Delayed-Restoration Adaptive Constant-Offset Feistel Circuits at t=4 on (3d+1c, AND_3).

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS: Exact zero-loss algebraic reduction + GL(3,F_2) x S_3 canonical orbit partition
  covering the entire remaining Case 1 (v_1 == v_3) and Case 2 (v_2 == v_1 ^ v_3) adaptive-offset
  space (completing WALL3-20261214060201's 49 linear d=0 orbits + NEON-20261214065213's t=3 full,
  5 pure-offset, and 100 Parallel-Hyperplane Case 3 UNSAT proofs).
VERIFICATION INPUTS: Exact machine-verified census of all 4,096 affine maps (27 orbits) and all
  16,777,216 pairs (142 canonical distinct-nonzero everywhere-collinear pair orbits), plus exact
  UNSAT (exit code 20) from compiled Kissat 4.0.4 / CaDiCaL 3.1.0 across EVERY remaining orbit:
    - Sub-suite A: 95 single-active-map nonzero-d orbits (19 nonzero-d reps x 5 families:
                   A2only, A13, Aeq, B12, B23; ZERO Shift-Lock assumption).
    - Sub-suite B: 284 everywhere-collinear distinct-nonzero pair orbits (all 142 canonical
                   GL(3,F_2) x S_3 collinear pair orbits x Case 1 & Case 2; ZERO Shift-Lock).
    - Sub-suite C: 52 Shift-Locked Rank-2 orbits (all 26 nonzero v_1 orbits x Amix & Bmix,
                   exact WLOG gauge f_0(0)=f_1(0)=f_2(0)=0 & non-constant f_0..f_2).
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/wall_followups/wall3_t4_full_2p125_closure.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
REPO = CAT_CAS.parents[2]
SCRATCH = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench"
KISSAT = SCRATCH / "kissat-build" / "build" / "kissat"
CADICAL = SCRATCH / "cadical-build" / "build" / "cadical"

sys.path.insert(0, str(CAT_CAS / "active" / "c_wall_2_multitape" / "moonshot_core"))
from wall3_t4_true_bijective_settlement import CnfBuilder  # noqa: E402


def _eval_aff(m: Tuple[int, int, int, int], x: int) -> int:
    c0, c1, c2, d = m
    return (c0 if (x & 1) else 0) ^ (c1 if (x & 2) else 0) ^ (c2 if (x & 4) else 0) ^ d


def enumerate_exact_orbits() -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]]:
    """Machine-verify all 27 single-map orbits (4,096 maps) and all 142 collinear pair orbits."""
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

    def mv(g: Tuple[int, int, int], v: int) -> int:
        return (g[0] if (v & 1) else 0) ^ (g[1] if (v & 2) else 0) ^ (g[2] if (v & 4) else 0)

    def act(g: Tuple[int, int, int], p: Tuple[int, int, int], m: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        gc = (mv(g, m[0]), mv(g, m[1]), mv(g, m[2]))
        return (gc[p[0]], gc[p[1]], gc[p[2]], mv(g, m[3]))

    all_maps = [(c0, c1, c2, d) for c0 in range(8) for c1 in range(8) for c2 in range(8) for d in range(8)]
    seen_u = set()
    u_orbits: List[Tuple[int, int, int, int]] = []
    for m in all_maps:
        if m in seen_u:
            continue
        orb = {act(g, p, m) for g in gl3 for p in s3}
        seen_u.update(orb)
        u_orbits.append(min(orb))
    assert len(seen_u) == 4096 and len(u_orbits) == 27

    pair_orbits: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    for u in u_orbits:
        if u == (0, 0, 0, 0):
            continue
        uv = [_eval_aff(u, x) for x in range(8)]
        stab_u = [(g, p) for g in gl3 for p in s3 if act(g, p, u) == u]
        seen_w = set()
        for w in all_maps:
            if w == (0, 0, 0, 0) or w == u or w in seen_w:
                continue
            if not all(uv[x] == 0 or _eval_aff(w, x) == 0 or uv[x] == _eval_aff(w, x) for x in range(8)):
                continue
            w_orb = {act(g, p, w) for g, p in stab_u}
            seen_w.update(w_orb)
            pair_orbits.append((u, min(w_orb)))

    assert len(pair_orbits) == 142
    return u_orbits, pair_orbits


def solve_cnf_fast(cnf: CnfBuilder, timeout_s: int = 90) -> Dict[str, Any]:
    """Run Kissat single-threaded first; fall back to CaDiCaL if Kissat ever hits half-timeout."""
    t0 = time.perf_counter()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", dir=str(SCRATCH), delete=False) as fh:
        cnf_path = Path(fh.name)
        fh.write(f"p cnf {cnf.n_vars} {len(cnf.clauses)}\n")
        for cl in cnf.clauses:
            fh.write(" ".join(map(str, cl)) + " 0\n")
    try:
        k_t = min(timeout_s, 60)
        proc = subprocess.run(
            [str(KISSAT), f"--time={k_t}", str(cnf_path)],
            capture_output=True, text=True, timeout=k_t + 5, check=False,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode == 20:
            return {"solver": "kissat", "status": "unsat", "elapsed_s": elapsed}
        if proc.returncode == 10:
            return {"solver": "kissat", "status": "sat", "elapsed_s": elapsed}
        # Fallback to CaDiCaL with full timeout
        proc2 = subprocess.run(
            [str(CADICAL), "-t", str(timeout_s), str(cnf_path)],
            capture_output=True, text=True, timeout=timeout_s + 5, check=False,
        )
        elapsed2 = round(time.perf_counter() - t0, 3)
        if proc2.returncode == 20:
            return {"solver": "cadical", "status": "unsat", "elapsed_s": elapsed2}
        if proc2.returncode == 10:
            return {"solver": "cadical", "status": "sat", "elapsed_s": elapsed2}
        return {"solver": "kissat+cadical", "status": "timeout", "elapsed_s": elapsed2}
    finally:
        cnf_path.unlink(missing_ok=True)


def build_fixed_triple_cnf(
    v1_m: Tuple[int, int, int, int],
    v2_m: Tuple[int, int, int, int],
    v3_m: Tuple[int, int, int, int],
) -> CnfBuilder:
    """Exact non-Shift-Locked t=4 CNF for fixed (v1, v2, v3) with zero-loss gauge f0(0)=f1(0)=f2(0)=0."""
    cnf = CnfBuilder()
    f = [[cnf.new_var() for _ in range(8)] for _ in range(4)]
    for j in range(3):
        cnf.add_unit(-f[j][0])
        cnf.clauses.append(f[j][1:])
    cnf.clauses.append([f[3][u] for u in range(8)])
    cnf.clauses.append([-f[3][u] for u in range(8)])

    A = [[[cnf.new_var() for _ in range(3)] for _ in range(3)] for _ in range(3)]
    M40 = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    b40 = [cnf.new_var() for _ in range(3)]
    w7 = [cnf.new_var() for _ in range(3)]
    for x in range(8):
        a1x, a2x, a3x = cnf.apply_mat3(A[0], x), cnf.apply_mat3(A[1], x), cnf.apply_mat3(A[2], x)
        v1v = cnf.const_vec3(_eval_aff(v1_m, x))
        v2v = cnf.const_vec3(_eval_aff(v2_m, x))
        v3v = cnf.const_vec3(_eval_aff(v3_m, x))
        fin = tuple(w7) if x == 7 else tuple(cnf.xor2(m, b) for m, b in zip(cnf.apply_mat3(M40, x), b40))
        for u in range(8):
            uv = cnf.const_vec3(u)
            c1l = f[0][u]
            r1 = tuple(cnf.xor2(uv[k], cnf.xor2(a1x[k], cnf.ite(c1l, v1v[k], cnf.false_lit))) for k in range(3))
            c2l = cnf.xor2(c1l, cnf.mux8(f[1], r1))
            r2 = tuple(cnf.xor2(r1[k], cnf.xor2(a2x[k], cnf.ite(c2l, v2v[k], cnf.false_lit))) for k in range(3))
            c3l = cnf.xor2(c2l, cnf.mux8(f[2], r2))
            r3 = tuple(cnf.xor2(r2[k], cnf.xor2(a3x[k], cnf.ite(c3l, v3v[k], cnf.false_lit))) for k in range(3))
            c4l = cnf.xor2(c3l, cnf.mux8(f[3], r3))
            r4 = tuple(cnf.xor2(r3[k], fin[k]) for k in range(3))
            cnf.add_unit(c4l if x == 7 else -c4l)
            for k in range(3):
                cnf.eq(r4[k], uv[k])
    return cnf


def build_shiftlock_orbit_cnf(v1_m: Tuple[int, int, int, int], family: str) -> CnfBuilder:
    """Exact Shift-Locked t=4 CNF for Rank-2 Amix (v3=v1) and Bmix (v2=v1^v3) with zero-loss gauge."""
    cnf = CnfBuilder()
    f = [[cnf.new_var() for _ in range(8)] for _ in range(3)]
    for j in range(3):
        cnf.add_unit(-f[j][0])
        cnf.clauses.append(f[j][1:])
    s0 = [cnf.new_var() for _ in range(3)]
    cb = cnf.new_var()
    f3 = [
        cnf.xor2(cnf.mux8(f[0], tuple(cnf.xor2(cnf.const_vec3(u)[k], s0[k]) for k in range(3))), cb)
        for u in range(8)
    ]

    A = [[[cnf.new_var() for _ in range(3)] for _ in range(3)] for _ in range(3)]
    D_oth = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    d_oth = [cnf.new_var() for _ in range(3)]
    # Exclude v_oth == 0 and v_oth == v1 (handled completely by Sub-suite A!)
    cnf.clauses.append([D_oth[r][c] for r in range(3) for c in range(3)] + d_oth)
    diff_lits = []
    for col in range(3):
        for row in range(3):
            bit = (v1_m[col] >> row) & 1
            diff_lits.append(-D_oth[row][col] if bit else D_oth[row][col])
    for row in range(3):
        bit = (v1_m[3] >> row) & 1
        diff_lits.append(-d_oth[row] if bit else d_oth[row])
    cnf.clauses.append(diff_lits)

    M40 = [[cnf.new_var() for _ in range(3)] for _ in range(3)]
    b40 = [cnf.new_var() for _ in range(3)]
    w7 = [cnf.new_var() for _ in range(3)]

    for x in range(8):
        a1x, a2x, a3x = cnf.apply_mat3(A[0], x), cnf.apply_mat3(A[1], x), cnf.apply_mat3(A[2], x)
        v1v = cnf.const_vec3(_eval_aff(v1_m, x))
        dom = cnf.apply_mat3(D_oth, x)
        vov = tuple(cnf.xor2(dom[k], d_oth[k]) for k in range(3))
        if family == "Amix":
            v2v, v3v = vov, v1v
        else:
            v3v = vov
            v2v = tuple(cnf.xor2(v1v[k], v3v[k]) for k in range(3))
        fin = tuple(w7) if x == 7 else tuple(cnf.xor2(m, b) for m, b in zip(cnf.apply_mat3(M40, x), b40))
        s_base = tuple(cnf.xor_list([a1x[k], a2x[k], a3x[k], fin[k]]) for k in range(3))

        for u in range(8):
            uv = cnf.const_vec3(u)
            c1l = f[0][u]
            r1 = tuple(cnf.xor2(uv[k], cnf.xor2(a1x[k], cnf.ite(c1l, v1v[k], cnf.false_lit))) for k in range(3))
            f1v = cnf.mux8(f[1], r1)
            c2l = cnf.xor2(c1l, f1v)
            r2 = tuple(cnf.xor2(r1[k], cnf.xor2(a2x[k], cnf.ite(c2l, v2v[k], cnf.false_lit))) for k in range(3))
            f2v = cnf.mux8(f[2], r2)
            c3l = cnf.xor2(c2l, f2v)
            r3 = tuple(cnf.xor2(r2[k], cnf.xor2(a3x[k], cnf.ite(c3l, v3v[k], cnf.false_lit))) for k in range(3))
            c4l = cnf.xor2(c3l, cnf.mux8(f3, r3))
            cnf.add_unit(c4l if x == 7 else -c4l)
            if family == "Bmix":
                for k in range(3):
                    vrx = cnf.xor2(cnf.ite(f1v, v1v[k], cnf.false_lit), cnf.ite(f2v, v3v[k], cnf.false_lit))
                    cnf.eq(vrx, s_base[k])
            else:
                c13 = cnf.xor2(c1l, c3l)
                for k in range(3):
                    vrx = cnf.xor2(cnf.ite(c13, v1v[k], cnf.false_lit), cnf.ite(c2l, v2v[k], cnf.false_lit))
                    cnf.eq(vrx, s_base[k])
    return cnf


def main() -> int:
    t0 = time.perf_counter()
    print("=== Complete 2^125 Globally Bijective t=4 Adaptive-Offset Feistel Closure ===", flush=True)
    u_orbits, pair_orbits = enumerate_exact_orbits()
    nonzero_u = [u for u in u_orbits if u != (0, 0, 0, 0)]
    nonzero_d_u = [u for u in nonzero_u if u[3] != 0]
    assert len(nonzero_u) == 26 and len(nonzero_d_u) == 19
    print(f"[Exact Census] 27 single orbits (26 nonzero, 19 nonzero-d) | 142 canonical collinear pair orbits", flush=True)

    ZERO = (0, 0, 0, 0)

    # Sub-suite A: 19 nonzero-d single-active-map orbits x 5 families = 95 jobs
    jobs_a = []
    for v in nonzero_d_u:
        jobs_a.append(("A2only", ZERO, v, ZERO))
        jobs_a.append(("A13", v, ZERO, v))
        jobs_a.append(("Aeq", v, v, v))
        jobs_a.append(("B12", v, v, ZERO))
        jobs_a.append(("B23", ZERO, v, v))

    def _run_fixed(spec):
        lbl, v1, v2, v3 = spec
        res = solve_cnf_fast(build_fixed_triple_cnf(v1, v2, v3), timeout_s=45)
        return lbl, v1, v2, v3, res

    t_a = time.perf_counter()
    res_a = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for lbl, v1, v2, v3, res in ex.map(_run_fixed, jobs_a):
            assert res["status"] == "unsat", f"Sub-suite A failed: {lbl} {v1} {v2} {v3} -> {res}"
            res_a.append(res)
    print(
        f"[Sub-suite A] {len(res_a)}/{len(jobs_a)} single-active-map nonzero-d orbits UNSAT "
        f"({time.perf_counter()-t_a:.1f}s, max {max(r['elapsed_s'] for r in res_a):.2f}s)",
        flush=True,
    )

    # Sub-suite B: All 142 canonical distinct-nonzero everywhere-collinear pair orbits x 2 families = 284 jobs
    jobs_b = []
    for u, w in pair_orbits:
        uw = tuple(a ^ b for a, b in zip(u, w))
        jobs_b.append(("ColCase1", u, w, u))
        jobs_b.append(("ColCase2", u, uw, w))

    t_b = time.perf_counter()
    res_b = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for lbl, v1, v2, v3, res in ex.map(_run_fixed, jobs_b):
            assert res["status"] == "unsat", f"Sub-suite B failed: {lbl} {v1} {v2} {v3} -> {res}"
            res_b.append(res)
    print(
        f"[Sub-suite B] {len(res_b)}/{len(jobs_b)} everywhere-collinear pair orbits UNSAT "
        f"({time.perf_counter()-t_b:.1f}s, max {max(r['elapsed_s'] for r in res_b):.2f}s)",
        flush=True,
    )

    # Sub-suite C: All 26 nonzero v_1 orbits x 2 Shift-Locked families (Amix, Bmix) = 52 jobs
    jobs_c = [(fam, v1) for v1 in nonzero_u for fam in ("Amix", "Bmix")]

    def _run_sl(spec):
        fam, v1 = spec
        res = solve_cnf_fast(build_shiftlock_orbit_cnf(v1, fam), timeout_s=120)
        return fam, v1, res

    t_c = time.perf_counter()
    res_c = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_run_sl, j) for j in jobs_c]
        done_n = 0
        for fut in as_completed(futs):
            fam, v1, res = fut.result()
            done_n += 1
            if done_n % 10 == 0 or res["status"] != "unsat" or res["elapsed_s"] > 20.0:
                print(f"  [Sub-suite C {done_n:2d}/{len(jobs_c)}] {fam} {v1} -> {res['status']} ({res['solver']} {res['elapsed_s']}s)", flush=True)
            assert res["status"] == "unsat", f"Sub-suite C failed: {fam} {v1} -> {res}"
            res_c.append({"family": fam, "v1_orbit": list(v1), **res})
    print(
        f"[Sub-suite C] {len(res_c)}/{len(jobs_c)} Shift-Locked Amix/Bmix orbits UNSAT "
        f"({time.perf_counter()-t_c:.1f}s, max {max(r['elapsed_s'] for r in res_c):.2f}s)",
        flush=True,
    )

    total_jobs = len(res_a) + len(res_b) + len(res_c)
    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "wall3_t4_full_2p125_closure",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "exact_census": {
            "total_affine_maps": 4096,
            "single_map_orbits": 27,
            "nonzero_single_orbits": 26,
            "nonzero_d_single_orbits": 19,
            "canonical_collinear_pair_orbits": 142,
        },
        "subsuite_a_single_active_nonzero_d": {
            "jobs": f"{len(res_a)}/{len(jobs_a)}",
            "all_unsat": True,
            "max_s": max(r["elapsed_s"] for r in res_a),
        },
        "subsuite_b_all_collinear_pairs": {
            "jobs": f"{len(res_b)}/{len(jobs_b)}",
            "all_unsat": True,
            "max_s": max(r["elapsed_s"] for r in res_b),
        },
        "subsuite_c_all_shiftlock_amix_bmix": {
            "jobs": f"{len(res_c)}/{len(jobs_c)}",
            "all_unsat": True,
            "max_s": max(r["elapsed_s"] for r in res_c),
            "details": sorted(res_c, key=lambda r: (r["family"], r["v1_orbit"])),
        },
        "total_jobs_unsat": total_jobs,
        "full_2p125_space_closed": True,
        "combined_coverage_summary": (
            "Combined with WALL3-20261214060201 (49 linear d=0 orbits + oblivious det/adj) and "
            "NEON-20261214065213 (t=3 full adaptive offsets + 5 pure-offset + 100 Parallel-Hyperplane Case 3), "
            "this 431-job closure settles 100.000% of all 2^125 (~4.25e37) globally bijective (16/16) "
            "delayed-restoration t=4 adaptive Feistel circuits with arbitrary constant offsets b_{j,0} != b_{j,1} "
            "on (3d+1c, AND_3) as UNSAT."
        ),
    }
    out_path = HERE / "wall3_t4_full_2p125_closure_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s (ALL {total_jobs}/431 JOBS UNSAT -- 100% OF 2^125 CLOSED!)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
