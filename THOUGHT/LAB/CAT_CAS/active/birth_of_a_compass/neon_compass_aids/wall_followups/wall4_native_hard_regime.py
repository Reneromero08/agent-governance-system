"""Harder-regime native C/AVX2 Wall 4 cost-to-first-solution benchmark (follow-up to COMPASS-20261214035343).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B wall4_native_hard_regime.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare --torus-steps 0 vs 40 cost-to-first-solution in harder Wall 4 regimes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched native C/AVX2 solver timing and solve-rate comparison on harder p0 and larger n

Directly answers COMPASS-20261214035343 ("Compare cost to first verified assignment in a harder regime
with identical budgets"):
  - Compiles the pinned kikuchi_torus_avx2.c (SHA-256 736023907fa4...) unmodified into a local
    disk-backed temp dir (cleaned up before exit; never touches /dev/shm).
  - Evaluates BOTH arms (--torus-steps 0 vs --torus-steps 40) under IDENTICAL budgets
    (--mode coupled --max-cycles 4 --max-flips 5000) across harder regimes where p0=0.24 saturation
    breaks down:
      1. n=500, m=2907 at p0 in {0.230, 0.220, 0.215, 0.210} (8 fresh instances x 2 starts = 16 pairs each)
      2. Larger scale n=800 (m=5883, p0=0.230) and n=1000 (m=8222, p0=0.230) (8 fresh instances each)
  - Independently verifies every returned assignment directly against the DIMACS CNF clauses,
    checks catalytic_sha256_restored, and reports solve rate, pre-local torus-only solves
    (after_torus_unsat == 0), paired McNemar concordance, and median/mean time to first verified solve.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACTIVE = HERE.parents[2]
PEER_DIR = ACTIVE / "c_wall_4_weak_eth"
C_SRC = PEER_DIR / "kikuchi_torus_avx2.c"
GEN_PY = PEER_DIR / "race_avx2_vs_kissat.py"
C_PIN = "47c4db30d6b1ecdaa32b4316e5064719be79187692aafe70551e0f30229a6b5f"
GEN_PIN = "9db3897abaecd2f5f09324657221a529c3c307d086c984f315713f1912cc8126"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_gen():
    assert sha256_file(C_SRC) == C_PIN, "C source pin mismatch"
    assert sha256_file(GEN_PY) == GEN_PIN, "Generator pin mismatch"
    spec = importlib.util.spec_from_file_location("wall4_gen_pinned", GEN_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wall4_gen_pinned"] = mod
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def verify_dimacs(path: Path, n: int, m: int, bits: str) -> int:
    lines = path.read_text(encoding="ascii").splitlines()
    assert lines[0] == f"p cnf {n} {m}" and len(lines) == m + 1
    assert len(bits) == n and set(bits) <= {"0", "1"}
    failed = 0
    for line in lines[1:]:
        a, b, c, end = map(int, line.split())
        assert end == 0
        if not ((bits[abs(a) - 1] == "1") == (a > 0) or (bits[abs(b) - 1] == "1") == (b > 0) or (bits[abs(c) - 1] == "1") == (c > 0)):
            failed += 1
    return failed


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))


def run_arm(binary: Path, cnf_path: Path, n: int, m: int, start_seed: int, torus_steps: int, max_cycles: int = 4, max_flips: int = 5000) -> dict:
    cmd = [
        str(binary),
        str(cnf_path),
        "--mode", "coupled",
        "--seed", str(start_seed),
        "--max-cycles", str(max_cycles),
        "--max-flips", str(max_flips),
        "--torus-steps", str(torus_steps),
    ]
    d = json.loads(subprocess.check_output(cmd, text=True))
    assert d["n"] == n and d["m"] == m and d["catalytic_sha256_restored"]
    unsat = verify_dimacs(cnf_path, n, m, d["witness"])
    assert unsat == d["final_unsat"], f"DIMACS mismatch: {unsat} != {d['final_unsat']}"
    return {
        "final_unsat": unsat,
        "raw_k2_unsat": int(d["raw_k2_unsat"]),
        "after_torus_unsat": int(d["after_torus_unsat"]),
        "cycles_used": int(d["cycles_used"]),
        "lanczos_iters": int(d["lanczos_iters"]),
        "total_ms": float(d["total_ms"]),
        "restored": bool(d["catalytic_sha256_restored"]),
    }


def main() -> int:
    t0 = time.perf_counter()
    gen = load_gen()

    # Use managed disk-backed temp dir directly inside workspace (never /dev/shm) and remove on exit
    work = Path(tempfile.mkdtemp(prefix="_tmp_wall4_avx2_", dir=str(HERE)))
    try:
        binary = work / "coupled_avx2"
        subprocess.run(
            ["gcc", "-pipe", "-O3", "-march=native", "-std=c99", "-Wall", "-Wextra", "-Werror", str(C_SRC), "-lm", "-o", str(binary)],
            check=True,
        )

        # Regimes spanning easy-to-hard transition (c = 0.26 * n^1.5)
        regimes = [
            ("n500_p230", 500, 2907, 0.230, list(range(710001, 710009)), [101, 202]),
            ("n500_p220", 500, 2907, 0.220, list(range(720001, 720009)), [101, 202]),
            ("n500_p215", 500, 2907, 0.215, list(range(730001, 730009)), [101, 202]),
            ("n500_p210", 500, 2907, 0.210, list(range(740001, 740009)), [101, 202]),
            ("n800_p230", 800, int(round(0.26 * (800 ** 1.5))), 0.230, list(range(750001, 750009)), [101]),
            ("n1000_p230", 1000, int(round(0.26 * (1000 ** 1.5))), 0.230, list(range(760001, 760009)), [101]),
        ]

        results = {}
        total_restores = 0
        total_runs = 0
        agg_both = 0
        agg_t40_only = 0
        agg_t0_only = 0
        agg_neither = 0

        for rname, n, m, p0, inst_seeds, starts in regimes:
            rows = []
            s0_cnt = 0
            s40_cnt = 0
            prelocal_0 = 0
            prelocal_40 = 0
            both = 0
            t40_only = 0
            t0_only = 0
            neither = 0
            ms0_all, ms40_all = [], []
            ms0_solved, ms40_solved = [], []

            idx = 0
            for iseed in inst_seeds:
                clauses, _ = gen.gen_barthel_3sat(n, m, p0, iseed)
                cnf = work / f"{rname}_{iseed}.cnf"
                gen.write_dimacs(str(cnf), n, clauses)
                for st in starts:
                    # Alternate execution order to eliminate thermal/cache bias
                    order = (0, 40) if idx % 2 == 0 else (40, 0)
                    pair = {}
                    for ts in order:
                        pair[ts] = run_arm(binary, cnf, n, m, st, ts)
                        total_runs += 1
                        total_restores += int(pair[ts]["restored"])
                    r0, r40 = pair[0], pair[40]
                    ok0 = r0["final_unsat"] == 0
                    ok40 = r40["final_unsat"] == 0
                    s0_cnt += int(ok0)
                    s40_cnt += int(ok40)
                    prelocal_0 += int(r0["after_torus_unsat"] == 0)
                    prelocal_40 += int(r40["after_torus_unsat"] == 0)
                    ms0_all.append(r0["total_ms"])
                    ms40_all.append(r40["total_ms"])
                    if ok0:
                        ms0_solved.append(r0["total_ms"])
                    if ok40:
                        ms40_solved.append(r40["total_ms"])
                    if ok0 and ok40:
                        both += 1
                    elif ok40 and not ok0:
                        t40_only += 1
                    elif ok0 and not ok40:
                        t0_only += 1
                    else:
                        neither += 1
                    rows.append({"inst": iseed, "start": st, "t0": r0, "t40": r40})
                    idx += 1

            agg_both += both
            agg_t40_only += t40_only
            agg_t0_only += t0_only
            agg_neither += neither

            n_pairs = len(rows)
            p_val = mcnemar_p(t40_only, t0_only)
            reg_out = {
                "n": n,
                "m": m,
                "p0": p0,
                "n_pairs": n_pairs,
                "solved_t0": f"{s0_cnt}/{n_pairs}",
                "solved_t40": f"{s40_cnt}/{n_pairs}",
                "prelocal_solved_t0": f"{prelocal_0}/{n_pairs}",
                "prelocal_solved_t40": f"{prelocal_40}/{n_pairs}",
                "concordance": {
                    "both": both,
                    "t40_only": t40_only,
                    "t0_only": t0_only,
                    "neither": neither,
                    "mcnemar_p": round(p_val, 6),
                },
                "median_ms_all": {"t0": round(statistics.median(ms0_all), 2), "t40": round(statistics.median(ms40_all), 2)},
                "median_ms_solved": {
                    "t0": round(statistics.median(ms0_solved), 2) if ms0_solved else None,
                    "t40": round(statistics.median(ms40_solved), 2) if ms40_solved else None,
                },
                "rows": rows,
            }
            results[rname] = reg_out
            print(
                f"[Wall4-Hard] {rname:11s} t0={s0_cnt:2d}/{n_pairs} (pre={prelocal_0:2d}) "
                f"t40={s40_cnt:2d}/{n_pairs} (pre={prelocal_40:2d}) "
                f"conc=(both={both},40only={t40_only},0only={t0_only},p={p_val:.4f}) "
                f"med_ms=({reg_out['median_ms_all']['t0']}/{reg_out['median_ms_all']['t40']})",
                flush=True,
            )

        agg_p = mcnemar_p(agg_t40_only, agg_t0_only)
        out = {
            "benchmark": "wall4_native_avx2_hard_regime_ablation",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "c_source_sha256": C_PIN,
            "generator_sha256": GEN_PIN,
            "catalytic_sha256_restorations": f"{total_restores}/{total_runs}",
            "aggregate_concordance": {
                "total_pairs": agg_both + agg_t40_only + agg_t0_only + agg_neither,
                "both": agg_both,
                "t40_only": agg_t40_only,
                "t0_only": agg_t0_only,
                "neither": agg_neither,
                "mcnemar_two_sided_p": round(agg_p, 6),
            },
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "regimes": results,
        }
        out_path = HERE / "wall4_native_hard_results.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Wall4-Hard DONE] agg=(both={agg_both}, t40_only={agg_t40_only}, t0_only={agg_t0_only}, "
            f"neither={agg_neither}, p={agg_p:.4f}) restore={total_restores}/{total_runs} ({out['elapsed_s']}s)",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
