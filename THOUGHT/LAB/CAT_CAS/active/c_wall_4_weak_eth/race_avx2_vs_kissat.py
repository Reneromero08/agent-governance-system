#!/usr/bin/env python3
"""race_avx2_vs_kissat.py - Multi-Seed Single-Threaded Scaling Race: C/AVX2 Kikuchi-Torus vs Kissat 4.0.4.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/race_avx2_vs_kissat.py
MOONSHOT_BRANCH: branch_3_wall4_sub_ks_kikuchi
CORE_TARGET: MISSION_MOONSHOT_below_KS_3SAT_higher_order_cavity
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Raw public DIMACS 3-CNF files written to LAW/CONTRACTS/_runs/_tmp/sat_bench/race_cnfs/ only.
  Neither Kissat 4.0.4 nor kikuchi_torus_avx2 receives x_star, p_0, or instance metadata.
VERIFICATION INPUTS:
  Independent pure-Python clause verification against the raw DIMACS clauses for every
  returned witness (0 false positives allowed), SHA-256 bit-exact catalytic tape restoration,
  and post-hoc planted overlap |<x_hat, x_star>| / n.

Three-suite audit (strictly single-threaded, sequential execution to eliminate cache/turbo bias):
  Suite A: Multi-seed scaling race on noisy sub-KS Barthel 3-SAT (p_0 = 0.240, m = 0.26 * n^1.5)
           across n in {300, 400, 500, 600, 800, 1000} (5 seeds each), n = 1500 (3 seeds),
           and n = 2000 (1 showcase seed), comparing:
             - Real compiled industrial SOTA Kissat 4.0.4 (10.0s cap; 12.0s at n=2000)
             - C++ Z3 CDCL (10.0s cap on n in {300, 400, 500})
             - Compiled C/AVX2 Thick-Restart Kikuchi K_2 + 3-Body T^n Phase-Cavity Lock (ours)
             - Compiled C/AVX2 ablations: k2_only, unseeded_torus, pairwise_torus
             - Exact GF(2) parity rank check (100% inconsistent due to 2% p_1 clauses)
  Suite B: Direct determinism audit answering commit 50c8ebbc (distinguishing_the_wall/METHOD.md):
           24 distinct deterministic Lanczos v0 starts on n = 500, m = 2907, p_0 = 0.240, seed = 9840.
  Suite C: Honest boundary audit (where Kissat 4.0.4 wins or both stall):
           - Below K_2 KS threshold: p_0 = 0.200, m = 0.26 * n^1.5 (n = 400, 500)
           - Above K_2 KS at stronger noise: p_0 = 0.200, m = 0.45 * n^1.5 (n = 500, 800)
           - Linear-density sparse regime: p_0 = 0.240, m = 4.26 * n (n = 300, 400)
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import z3

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))
SCRATCH_ROOT = os.path.join(REPO_ROOT, "LAW", "CONTRACTS", "_runs", "_tmp", "sat_bench")
KISSAT_BIN = os.environ.get("KISSAT_BIN", os.path.join(SCRATCH_ROOT, "kissat-build", "build", "kissat"))
AVX2_BIN = os.path.join(SCRATCH_ROOT, "kikuchi_torus_avx2")
AVX2_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kikuchi_torus_avx2.c")
CNF_DIR = os.path.join(SCRATCH_ROOT, "race_cnfs")


def ensure_binaries() -> None:
    os.makedirs(CNF_DIR, exist_ok=True)
    if not os.path.isfile(KISSAT_BIN):
        raise RuntimeError(f"Missing compiled Kissat binary at {KISSAT_BIN}")
    need_compile = (not os.path.isfile(AVX2_BIN)) or (
        os.path.getmtime(AVX2_SRC) > os.path.getmtime(AVX2_BIN)
    )
    if need_compile:
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c99",
            "-Wall", "-Wextra", "-Werror",
            AVX2_SRC, "-lm", "-o", AVX2_BIN,
        ]
        subprocess.run(cmd, check=True)


def gen_barthel_3sat(
    n: int, m: int, p0: float, seed: int
) -> Tuple[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]], List[int]]:
    rng = random.Random(seed)
    x_star = [1 if rng.randrange(2) else -1 for _ in range(n)]
    q3, q2 = p0, 0.5 - 2.0 * p0
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 3)
        u = rng.random()
        k_sat = 3 if u < q3 else (2 if u < q3 + q2 else 1)
        sat_pos = set(rng.sample(range(3), k_sat))
        signs = tuple(x_star[vs[j]] if j in sat_pos else -x_star[vs[j]] for j in range(3))
        clauses.append((tuple(vs), signs))
    return clauses, x_star


def write_dimacs(path: str, n: int, clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]) -> None:
    with open(path, "w", encoding="ascii") as f:
        f.write(f"p cnf {n} {len(clauses)}\n")
        for (v0, v1, v2), (s0, s1, s2) in clauses:
            f.write(f"{s0 * (v0 + 1)} {s1 * (v1 + 1)} {s2 * (v2 + 1)} 0\n")


def count_unsat(clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]], x_spin: List[int]) -> int:
    return sum(
        1
        for (v0, v1, v2), (s0, s1, s2) in clauses
        if not (s0 * x_spin[v0] > 0 or s1 * x_spin[v1] > 0 or s2 * x_spin[v2] > 0)
    )


def overlap(x_spin: List[int], x_star: List[int]) -> float:
    return abs(sum(a * b for a, b in zip(x_spin, x_star))) / float(len(x_star))


def gf2_inconsistent_count(n: int, clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]) -> int:
    pivs: Dict[int, int] = {}
    rhs = 1 << n
    inconsistent = 0
    for (v0, v1, v2), (s0, s1, s2) in clauses:
        cur = (1 << v0) | (1 << v1) | (1 << v2) | (rhs if s0 * s1 * s2 == -1 else 0)
        while cur:
            if cur == rhs:
                inconsistent += 1
                break
            low = cur & -cur
            if low in pivs:
                cur ^= pivs[low]
            else:
                pivs[low] = cur
                break
    return inconsistent


def run_kissat(
    cnf_path: str,
    n: int,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    x_star: List[int],
    timeout_s: int = 10,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [KISSAT_BIN, f"--time={timeout_s}", cnf_path],
            capture_output=True,
            text=True,
            timeout=timeout_s + 2.0,
            check=False,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        out = proc.stdout
    except subprocess.TimeoutExpired:
        ms = timeout_s * 1000.0
        return {"status": "TIMEOUT", "ms": round(ms, 2), "unsat": -1, "ov": 0.0}

    status = "TIMEOUT"
    vals: Dict[int, int] = {}
    for line in out.splitlines():
        if line.startswith("s "):
            if "SATISFIABLE" in line and "UNSATISFIABLE" not in line:
                status = "SAT"
            elif "UNSATISFIABLE" in line:
                status = "UNSAT"
        elif line.startswith("v "):
            for tok in line[2:].split():
                lit = int(tok)
                if lit == 0:
                    continue
                vals[abs(lit) - 1] = 1 if lit > 0 else -1

    if status == "SAT":
        x = [vals.get(i, 1) for i in range(n)]
        u = count_unsat(clauses, x)
        if u != 0:
            raise AssertionError(f"Kissat witness verification FAILED: unsat={u}")
        return {"status": "SAT", "ms": round(ms, 2), "unsat": 0, "ov": round(overlap(x, x_star), 4)}
    return {"status": status, "ms": round(ms, 2), "unsat": -1, "ov": 0.0}


def run_z3(
    n: int,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    x_star: List[int],
    timeout_ms: int = 10000,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sol = z3.Solver()
    sol.set("timeout", timeout_ms)
    bvs = [z3.Bool(f"x{i}") for i in range(n)]
    for (v0, v1, v2), (s0, s1, s2) in clauses:
        sol.add(
            z3.Or(
                bvs[v0] if s0 > 0 else z3.Not(bvs[v0]),
                bvs[v1] if s1 > 0 else z3.Not(bvs[v1]),
                bvs[v2] if s2 > 0 else z3.Not(bvs[v2]),
            )
        )
    res = sol.check()
    ms = (time.perf_counter() - t0) * 1000.0
    if res == z3.sat:
        mod = sol.model()
        x = [1 if z3.is_true(mod.evaluate(bvs[i], model_completion=True)) else -1 for i in range(n)]
        u = count_unsat(clauses, x)
        if u != 0:
            raise AssertionError(f"Z3 witness verification FAILED: unsat={u}")
        return {"status": "SAT", "ms": round(ms, 2), "unsat": 0, "ov": round(overlap(x, x_star), 4)}
    return {"status": str(res).upper(), "ms": round(ms, 2), "unsat": -1, "ov": 0.0}


def run_avx2(
    cnf_path: str,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    x_star: List[int],
    mode: str = "coupled",
    seed: int = 1337,
    max_cycles: int = 4,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    cmd = [
        AVX2_BIN, cnf_path,
        "--mode", mode,
        "--seed", str(seed),
        "--max-cycles", str(max_cycles),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=True)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "ms": round(timeout_s * 1000.0, 2), "unsat": -1, "ov": 0.0, "sha_ok": False}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(proc.stdout)
    w = [1 if ch == "1" else -1 for ch in data["witness"]]
    u_py = count_unsat(clauses, w)
    if u_py != int(data["final_unsat"]):
        raise AssertionError(f"C/Python unsat mismatch: C={data['final_unsat']} Py={u_py}")
    if not data["catalytic_sha256_restored"]:
        raise AssertionError("Catalytic SHA-256 tape restoration failed!")
    ov = overlap(w, x_star)
    return {
        "status": "SAT" if u_py == 0 else "UNSOLVED",
        "ms": round(float(data["total_ms"]), 2),
        "wall_ms": round(wall_ms, 2),
        "k2_ms": round(float(data["k2_ms"]), 2),
        "torus_ms": round(float(data["torus_ms"]), 2),
        "polish_ms": round(float(data["polish_ms"]), 2),
        "unsat": u_py,
        "raw_k2_unsat": int(data["raw_k2_unsat"]),
        "after_torus_unsat": int(data["after_torus_unsat"]),
        "cycles_used": int(data["cycles_used"]),
        "winning_ritz_rank": int(data["winning_ritz_rank"]),
        "lanczos_iters": int(data["lanczos_iters"]),
        "ov": round(ov, 4),
        "sha_ok": bool(data["catalytic_sha256_restored"]),
    }


def summary_stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "ci95_half": 0.0}
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
    ci95 = 1.96 * std_v / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return {
        "mean": round(mean_v, 2),
        "std": round(std_v, 2),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "ci95_half": round(ci95, 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    ensure_binaries()

    kissat_ver = subprocess.check_output([KISSAT_BIN, "--version"], text=True).strip()

    # ---------- SUITE A: Multi-Seed Scaling Race (p_0 = 0.240, m = 0.26 * n^1.5) ----------
    suite_a_specs: List[Tuple[int, int, int]] = [
        (300, 5, 10),
        (400, 5, 10),
        (500, 5, 10),
        (600, 5, 10),
        (800, 5, 10),
        (1000, 5, 10),
        (1500, 3, 10),
        (2000, 1, 15),
    ]
    suite_a_rows: List[Dict[str, Any]] = []
    tot_instances = 0
    tot_kissat = 0
    tot_coupled = 0
    tot_k2_only = 0
    tot_unseeded = 0
    tot_pairwise = 0

    for n, n_seeds, cap_s in suite_a_specs:
        m = int(round(0.26 * (n ** 1.5)))
        k_solved = 0
        z3_solved: Optional[int] = 0 if n <= 500 else None
        c_solved = 0
        k2o_solved = 0
        un_solved = 0
        pw_solved = 0
        gf2_inconsistent_all = True

        k_times: List[float] = []
        z3_times: List[float] = []
        c_times: List[float] = []
        c_ovs: List[float] = []
        k_ovs: List[float] = []
        c_cycles: List[int] = []
        per_seed_details: List[Dict[str, Any]] = []

        for s_idx in range(n_seeds):
            inst_seed = 9100 + n + 240 + 1000 * s_idx
            clauses, x_star = gen_barthel_3sat(n, m, 0.240, seed=inst_seed)
            cnf_path = os.path.join(CNF_DIR, f"suiteA_n{n}_s{s_idx}.cnf")
            write_dimacs(cnf_path, n, clauses)

            gf2_inc = gf2_inconsistent_count(n, clauses)
            if gf2_inc == 0:
                gf2_inconsistent_all = False

            rk = run_kissat(cnf_path, n, clauses, x_star, timeout_s=cap_s)
            k_times.append(rk["ms"])
            if rk["status"] == "SAT":
                k_solved += 1
                k_ovs.append(rk["ov"])

            rz: Optional[Dict[str, Any]] = None
            if n <= 500:
                rz = run_z3(n, clauses, x_star, timeout_ms=cap_s * 1000)
                z3_times.append(rz["ms"])
                if rz["status"] == "SAT" and z3_solved is not None:
                    z3_solved += 1

            rc = run_avx2(cnf_path, clauses, x_star, mode="coupled", seed=1337, max_cycles=4, timeout_s=float(cap_s) + 5.0)
            c_times.append(rc["ms"])
            c_ovs.append(rc["ov"])
            c_cycles.append(rc.get("cycles_used", 0))
            if rc["status"] == "SAT":
                c_solved += 1

            rk2o = run_avx2(cnf_path, clauses, x_star, mode="k2_only", seed=1337, max_cycles=1, timeout_s=float(cap_s) + 5.0)
            if rk2o["status"] == "SAT":
                k2o_solved += 1

            run_u = run_avx2(cnf_path, clauses, x_star, mode="unseeded_torus", seed=1337, timeout_s=float(cap_s) + 5.0)
            if run_u["status"] == "SAT":
                un_solved += 1

            run_p = run_avx2(cnf_path, clauses, x_star, mode="pairwise_torus", seed=1337, timeout_s=float(cap_s) + 5.0)
            if run_p["status"] == "SAT":
                pw_solved += 1

            per_seed_details.append({
                "seed": inst_seed,
                "gf2_inc": gf2_inc,
                "kissat": rk["status"],
                "kissat_ms": rk["ms"],
                "z3": rz["status"] if rz else "SKIP",
                "z3_ms": rz["ms"] if rz else None,
                "coupled": rc["status"],
                "coupled_ms": rc["ms"],
                "coupled_ov": rc["ov"],
                "coupled_cyc": rc.get("cycles_used", 0),
                "coupled_ritz": rc.get("winning_ritz_rank", -1),
                "k2_only_unsat": rk2o["unsat"],
                "unseeded_unsat": run_u["unsat"],
                "pairwise_unsat": run_p["unsat"],
            })

        tot_instances += n_seeds
        tot_kissat += k_solved
        tot_coupled += c_solved
        tot_k2_only += k2o_solved
        tot_unseeded += un_solved
        tot_pairwise += pw_solved

        k_med = statistics.median(k_times)
        c_med = statistics.median(c_times)
        gamma_med = round(k_med / c_med, 2) if c_med > 0 else 0.0
        gamma_is_lower_bound = (k_solved < n_seeds)

        suite_a_rows.append({
            "n": n,
            "m": m,
            "alpha": round(m / float(n), 2),
            "seeds": n_seeds,
            "timeout_s": cap_s,
            "gf2_all_inconsistent": gf2_inconsistent_all,
            "kissat_solved": f"{k_solved}/{n_seeds}",
            "kissat_ms_stats": summary_stats(k_times),
            "z3_solved": f"{z3_solved}/{n_seeds}" if z3_solved is not None else "SKIP(>500)",
            "z3_ms_stats": summary_stats(z3_times) if z3_times else None,
            "coupled_solved": f"{c_solved}/{n_seeds}",
            "coupled_ms_stats": summary_stats(c_times),
            "coupled_ov_mean": round(statistics.mean(c_ovs), 4),
            "coupled_ov_std": round(statistics.stdev(c_ovs), 4) if len(c_ovs) > 1 else 0.0,
            "k2_only_solved": f"{k2o_solved}/{n_seeds}",
            "unseeded_solved": f"{un_solved}/{n_seeds}",
            "pairwise_solved": f"{pw_solved}/{n_seeds}",
            "gamma_median_kissat_over_ours": gamma_med,
            "gamma_is_lower_bound": gamma_is_lower_bound,
            "details": per_seed_details,
        })
        print(
            f"[Suite A] n={n:4d} m={m:5d} ({n_seeds} seeds): "
            f"Kissat={k_solved}/{n_seeds} (med {k_med:.1f}ms) | "
            f"Ours={c_solved}/{n_seeds} (med {c_med:.1f}ms, ov={statistics.mean(c_ovs):.4f}) | "
            f"Gamma={'>' if gamma_is_lower_bound else ''}{gamma_med:.2f}x | "
            f"k2o={k2o_solved}/{n_seeds} un={un_solved}/{n_seeds} pw={pw_solved}/{n_seeds}",
            file=sys.stderr,
            flush=True,
        )

    # ---------- SUITE B: 24-Start Determinism Audit on n=500 (50c8ebbc response) ----------
    n_b, m_b = 500, int(round(0.26 * (500 ** 1.5)))
    cl_b, xs_b = gen_barthel_3sat(n_b, m_b, 0.240, seed=9100 + 500 + 240)
    cnf_b = os.path.join(CNF_DIR, "suiteB_n500_50c8ebbc.cnf")
    write_dimacs(cnf_b, n_b, cl_b)

    b_coupled_ok = 0
    b_k2o_ok = 0
    b_un_ok = 0
    b_times: List[float] = []
    b_ovs: List[float] = []
    b_cycs: List[int] = []
    for st_seed in range(24):
        rc = run_avx2(cnf_b, cl_b, xs_b, mode="coupled", seed=10000 + st_seed, max_cycles=4)
        b_times.append(rc["ms"])
        b_ovs.append(rc["ov"])
        b_cycs.append(rc.get("cycles_used", 0))
        if rc["status"] == "SAT":
            b_coupled_ok += 1
        rk2o = run_avx2(cnf_b, cl_b, xs_b, mode="k2_only", seed=10000 + st_seed, max_cycles=1)
        if rk2o["status"] == "SAT":
            b_k2o_ok += 1
        ru = run_avx2(cnf_b, cl_b, xs_b, mode="unseeded_torus", seed=10000 + st_seed)
        if ru["status"] == "SAT":
            b_un_ok += 1
    print(
        f"[Suite B] n=500 24-start audit: coupled={b_coupled_ok}/24 "
        f"(ms mean={statistics.mean(b_times):.1f} std={statistics.stdev(b_times):.1f}, "
        f"ov mean={statistics.mean(b_ovs):.4f}) | k2_only={b_k2o_ok}/24 | unseeded={b_un_ok}/24",
        file=sys.stderr,
        flush=True,
    )

    # ---------- SUITE C: Honest Boundaries (where Kissat wins or both stall) ----------
    suite_c_specs = [
        ("below_k2_ks_p0_0p200_c0p26", 400, 0.200, int(round(0.26 * (400 ** 1.5))), 3, 10),
        ("below_k2_ks_p0_0p200_c0p26", 500, 0.200, int(round(0.26 * (500 ** 1.5))), 3, 10),
        ("above_k2_ks_p0_0p200_c0p45", 500, 0.200, int(round(0.45 * (500 ** 1.5))), 3, 10),
        ("above_k2_ks_p0_0p200_c0p45", 800, 0.200, int(round(0.45 * (800 ** 1.5))), 3, 10),
        ("linear_sparse_p0_0p240_a4p26", 300, 0.240, int(round(4.26 * 300)), 3, 10),
        ("linear_sparse_p0_0p240_a4p26", 400, 0.240, int(round(4.26 * 400)), 3, 10),
    ]
    suite_c_rows: List[Dict[str, Any]] = []
    for label, n_c, p0_c, m_c, n_seeds_c, cap_c in suite_c_specs:
        k_ok = 0
        c_ok = 0
        k_ts: List[float] = []
        c_ts: List[float] = []
        c_us: List[int] = []
        c_os: List[float] = []
        for s_idx in range(n_seeds_c):
            iseed = 7000 + n_c + int(round(p0_c * 1000)) + 1000 * s_idx + m_c % 97
            cl_c, xs_c = gen_barthel_3sat(n_c, m_c, p0_c, seed=iseed)
            cp = os.path.join(CNF_DIR, f"suiteC_{label}_n{n_c}_s{s_idx}.cnf")
            write_dimacs(cp, n_c, cl_c)
            rk = run_kissat(cp, n_c, cl_c, xs_c, timeout_s=cap_c)
            rc = run_avx2(cp, cl_c, xs_c, mode="coupled", seed=1337, max_cycles=4)
            k_ts.append(rk["ms"])
            c_ts.append(rc["ms"])
            c_us.append(rc["unsat"])
            c_os.append(rc["ov"])
            if rk["status"] == "SAT":
                k_ok += 1
            if rc["status"] == "SAT":
                c_ok += 1
        suite_c_rows.append({
            "regime": label,
            "n": n_c,
            "m": m_c,
            "alpha": round(m_c / float(n_c), 2),
            "p0": p0_c,
            "seeds": n_seeds_c,
            "kissat_solved": f"{k_ok}/{n_seeds_c}",
            "kissat_ms_stats": summary_stats(k_ts),
            "coupled_solved": f"{c_ok}/{n_seeds_c}",
            "coupled_ms_stats": summary_stats(c_ts),
            "coupled_unsat_mean": round(statistics.mean(c_us), 1),
            "coupled_ov_mean": round(statistics.mean(c_os), 4),
            "coupled_ov_std": round(statistics.stdev(c_os), 4) if len(c_os) > 1 else 0.0,
        })
        print(
            f"[Suite C] {label:28s} n={n_c:3d} m={m_c:4d}: "
            f"Kissat={k_ok}/{n_seeds_c} (med {statistics.median(k_ts):.1f}ms) | "
            f"Ours={c_ok}/{n_seeds_c} (med {statistics.median(c_ts):.1f}ms, ov={statistics.mean(c_os):.4f})",
            file=sys.stderr,
            flush=True,
        )

    report = {
        "script": "race_avx2_vs_kissat.py",
        "branch_status": "OPEN",
        "engine_binary": "kikuchi_torus_avx2.c (-O3 -march=native, single-threaded)",
        "external_sota": f"Kissat {kissat_ver} (single-threaded) + Z3 CDCL",
        "suite_a_multiseed_scaling_race": {
            "total_instances": tot_instances,
            "kissat_total_solved": f"{tot_kissat}/{tot_instances}",
            "coupled_total_solved": f"{tot_coupled}/{tot_instances}",
            "k2_only_total_solved": f"{tot_k2_only}/{tot_instances}",
            "unseeded_total_solved": f"{tot_unseeded}/{tot_instances}",
            "pairwise_total_solved": f"{tot_pairwise}/{tot_instances}",
            "rows": suite_a_rows,
        },
        "suite_b_50c8ebbc_n500_24_starts": {
            "n": n_b,
            "m": m_b,
            "p0": 0.240,
            "instance_seed": 9100 + 500 + 240,
            "starts": 24,
            "coupled_solved": f"{b_coupled_ok}/24",
            "k2_only_solved": f"{b_k2o_ok}/24",
            "unseeded_torus_solved": f"{b_un_ok}/24",
            "coupled_ms_stats": summary_stats(b_times),
            "coupled_ov_mean": round(statistics.mean(b_ovs), 4),
            "coupled_ov_std": round(statistics.stdev(b_ovs), 4),
            "cycles_min": min(b_cycs),
            "cycles_max": max(b_cycs),
        },
        "suite_c_honest_boundaries": suite_c_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
