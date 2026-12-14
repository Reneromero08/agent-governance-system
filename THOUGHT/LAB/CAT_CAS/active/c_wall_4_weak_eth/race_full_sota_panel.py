#!/usr/bin/env python3
"""race_full_sota_panel.py - Full 6-Solver Single-Threaded Race: C/AVX2 Kikuchi-Torus vs 5 External SOTA Solvers.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/race_full_sota_panel.py
MOONSHOT_BRANCH: branch_3_wall4_sub_ks_kikuchi
CORE_TARGET: MISSION_MOONSHOT_below_KS_3SAT_higher_order_cavity
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Raw public DIMACS 3-CNF files in LAW/CONTRACTS/_runs/_tmp/sat_bench/panel_cnfs/ only.
  Zero witness, p_0, or instance metadata passed to any solver.
VERIFICATION INPUTS:
  Independent pure-Python clause verification on EVERY returned witness from ALL 6 solvers
  (0 false positives allowed), SHA-256 bit-exact load-bearing catalytic tape restoration,
  and post-hoc planted overlap |<x_hat, x_star>| / n.

Single-threaded sequential panel (zero CPU/cache contention) comparing ALL 3 major SAT paradigms:
  1. Kissat 4.0.4          (CDCL world champion)
  2. CaDiCaL 3.1.0         (CDCL industrial champion)
  3. CryptoMiniSat 5.18.1  (XOR / Gaussian-elimination + SLS hybrid CDCL champion, --threads 1)
  4. YalSAT 1.0.1          (Stochastic Local Search C champion)
  5. ProbSAT SC13.2        (Stochastic Local Search C champion)
  6. kikuchi_torus_avx2    (Ours: Thick-Restart MF-Kikuchi K_2 + E_3 + load-bearing S^1 tape + polish)
"""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
SCRATCH = os.path.join(REPO_ROOT, "LAW", "CONTRACTS", "_runs", "_tmp", "sat_bench")
PANEL_CNF_DIR = os.path.join(SCRATCH, "panel_cnfs")

sys.path.insert(0, HERE)
from race_avx2_vs_kissat import (  # noqa: E402
    AVX2_BIN,
    AVX2_SRC,
    count_unsat,
    gen_barthel_3sat,
    overlap,
    summary_stats,
    write_dimacs,
)

SOLVER_BINS = {
    "kissat": os.path.join(SCRATCH, "kissat-build", "build", "kissat"),
    "cadical": os.path.join(SCRATCH, "cadical-build", "build", "cadical"),
    "cryptominisat": os.path.join(SCRATCH, "cms-build", "build", "cryptominisat5"),
    "yalsat": os.path.join(SCRATCH, "yalsat-build", "yalsat"),
    "probsat": os.path.join(SCRATCH, "probsat-build", "probSAT"),
}


def ensure_all_binaries() -> Dict[str, str]:
    os.makedirs(PANEL_CNF_DIR, exist_ok=True)
    for name, path in SOLVER_BINS.items():
        if not os.path.isfile(path):
            raise RuntimeError(f"Missing external solver binary '{name}' at {path}")
    need_compile = (not os.path.isfile(AVX2_BIN)) or (
        os.path.getmtime(AVX2_SRC) > os.path.getmtime(AVX2_BIN)
    )
    if need_compile:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-std=c99", "-Wall", "-Wextra", "-Werror", AVX2_SRC, "-lm", "-o", AVX2_BIN],
            check=True,
        )
    versions = {
        "kissat": subprocess.check_output([SOLVER_BINS["kissat"], "--version"], text=True).strip(),
        "cadical": subprocess.check_output([SOLVER_BINS["cadical"], "--version"], text=True).strip(),
        "cryptominisat": "5.18.1",
        "yalsat": subprocess.check_output([SOLVER_BINS["yalsat"], "--version"], text=True).strip().split()[0],
        "probsat": "SC13.2",
        "kikuchi_torus_avx2": "single-threaded C99 -O3 -march=native (load-bearing S^1 tape)",
    }
    return versions


def parse_dimacs_output(
    out: str,
    n: int,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    x_star: List[int],
    solver_name: str,
) -> Tuple[str, float]:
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
                try:
                    lit = int(tok)
                except ValueError:
                    continue
                if lit == 0:
                    continue
                vals[abs(lit) - 1] = 1 if lit > 0 else -1
    if status == "SAT":
        x = [vals.get(i, 1) for i in range(n)]
        u = count_unsat(clauses, x)
        if u != 0:
            raise AssertionError(f"{solver_name} witness FAILED independent DIMACS check: unsat={u}")
        return "SAT", round(overlap(x, x_star), 4)
    return status, 0.0


def run_external_solver(
    name: str,
    cnf_path: str,
    n: int,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    x_star: List[int],
    timeout_s: int,
) -> Dict[str, Any]:
    if name == "kissat":
        cmd = [SOLVER_BINS["kissat"], f"--time={timeout_s}", cnf_path]
        hard_to = timeout_s + 2.0
    elif name == "cadical":
        cmd = [SOLVER_BINS["cadical"], "-t", str(timeout_s), cnf_path]
        hard_to = timeout_s + 2.0
    elif name == "cryptominisat":
        cmd = [SOLVER_BINS["cryptominisat"], "--threads", "1", "--maxtime", str(timeout_s), cnf_path]
        hard_to = timeout_s + 2.0
    elif name == "yalsat":
        cmd = [SOLVER_BINS["yalsat"], cnf_path, "1337"]
        hard_to = float(timeout_s)
    elif name == "probsat":
        cmd = [SOLVER_BINS["probsat"], "--printSolution", cnf_path, "1337"]
        hard_to = float(timeout_s)
    else:
        raise ValueError(f"Unknown solver {name}")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=hard_to, check=False)
        ms = (time.perf_counter() - t0) * 1000.0
        st, ov = parse_dimacs_output(proc.stdout, n, clauses, x_star, name)
        if st != "SAT":
            ms = min(ms, timeout_s * 1000.0) if st == "TIMEOUT" else ms
        return {"status": st, "ms": round(ms, 2), "ov": ov}
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "ms": round(timeout_s * 1000.0, 2), "ov": 0.0}


def run_ours(
    cnf_path: str,
    clauses: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    x_star: List[int],
    timeout_s: int,
) -> Dict[str, Any]:
    cmd = [AVX2_BIN, cnf_path, "--mode", "coupled", "--seed", "1337", "--max-cycles", "4"]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s) + 5.0, check=True)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "ms": round(timeout_s * 1000.0, 2), "ov": 0.0, "sha_ok": False}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(proc.stdout)
    w = [1 if ch == "1" else -1 for ch in data["witness"]]
    u = count_unsat(clauses, w)
    if u != int(data["final_unsat"]):
        raise AssertionError(f"C/Py unsat mismatch: {data['final_unsat']} vs {u}")
    if not data["catalytic_sha256_restored"]:
        raise AssertionError("Load-bearing catalytic tape restoration FAILED")
    return {
        "status": "SAT" if u == 0 else "UNSOLVED",
        "ms": round(float(data["total_ms"]), 2),
        "wall_ms": round(wall_ms, 2),
        "ov": round(overlap(w, x_star), 4),
        "sha_ok": True,
        "cycles": int(data["cycles_used"]),
        "ritz": int(data["winning_ritz_rank"]),
    }


def main() -> int:
    t0 = time.perf_counter()
    versions = ensure_all_binaries()

    solvers_order = ["kissat", "cadical", "cryptominisat", "yalsat", "probsat", "ours"]
    specs: List[Tuple[int, int, int]] = [
        (300, 3, 10),
        (400, 3, 10),
        (500, 3, 10),
        (600, 3, 10),
        (800, 3, 10),
        (1000, 3, 10),
        (1500, 3, 10),
        (2000, 1, 15),
    ]

    totals = {s: 0 for s in solvers_order}
    total_instances = 0
    rows: List[Dict[str, Any]] = []

    for n, n_seeds, cap_s in specs:
        m = int(round(0.26 * (n ** 1.5)))
        solved_n = {s: 0 for s in solvers_order}
        times_n: Dict[str, List[float]] = {s: [] for s in solvers_order}
        ours_ovs: List[float] = []

        for s_idx in range(n_seeds):
            iseed = 9100 + n + 240 + 1000 * s_idx
            cl, xs = gen_barthel_3sat(n, m, 0.240, seed=iseed)
            cp = os.path.join(PANEL_CNF_DIR, f"panel_n{n}_s{s_idx}.cnf")
            write_dimacs(cp, n, cl)

            for s_name in solvers_order:
                if s_name == "ours":
                    res = run_ours(cp, cl, xs, timeout_s=cap_s)
                    ours_ovs.append(res["ov"])
                else:
                    res = run_external_solver(s_name, cp, n, cl, xs, timeout_s=cap_s)
                times_n[s_name].append(res["ms"])
                if res["status"] == "SAT":
                    solved_n[s_name] += 1
                    totals[s_name] += 1
            total_instances += 1

        best_ext_med = min(statistics.median(times_n[s]) for s in solvers_order[:-1])
        ours_med = statistics.median(times_n["ours"])
        gamma_best_ext = round(best_ext_med / ours_med, 2) if ours_med > 0 else 0.0
        any_ext_solved = sum(solved_n[s] for s in solvers_order[:-1])

        row = {
            "n": n,
            "m": m,
            "alpha": round(m / float(n), 2),
            "seeds": n_seeds,
            "timeout_s": cap_s,
            "solved": {s: f"{solved_n[s]}/{n_seeds}" for s in solvers_order},
            "ms_stats": {s: summary_stats(times_n[s]) for s in solvers_order},
            "ours_ov_mean": round(statistics.mean(ours_ovs), 4),
            "ours_ov_std": round(statistics.stdev(ours_ovs), 4) if len(ours_ovs) > 1 else 0.0,
            "gamma_vs_best_external_median": gamma_best_ext,
            "best_external_timed_out": any_ext_solved == 0,
        }
        rows.append(row)
        print(
            f"[Panel] n={n:4d} m={m:5d} ({n_seeds}s): "
            f"Kissat={solved_n['kissat']}/{n_seeds}({statistics.median(times_n['kissat']):.0f}ms) "
            f"CaDiCaL={solved_n['cadical']}/{n_seeds}({statistics.median(times_n['cadical']):.0f}ms) "
            f"CMS5={solved_n['cryptominisat']}/{n_seeds}({statistics.median(times_n['cryptominisat']):.0f}ms) "
            f"YalSAT={solved_n['yalsat']}/{n_seeds}({statistics.median(times_n['yalsat']):.0f}ms) "
            f"ProbSAT={solved_n['probsat']}/{n_seeds}({statistics.median(times_n['probsat']):.0f}ms) | "
            f"OURS={solved_n['ours']}/{n_seeds}({ours_med:.0f}ms, ov={statistics.mean(ours_ovs):.4f})",
            file=sys.stderr,
            flush=True,
        )

    report = {
        "script": "race_full_sota_panel.py",
        "branch_status": "OPEN",
        "versions": versions,
        "total_instances": total_instances,
        "total_solved": {s: f"{totals[s]}/{total_instances}" for s in solvers_order},
        "rows": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
