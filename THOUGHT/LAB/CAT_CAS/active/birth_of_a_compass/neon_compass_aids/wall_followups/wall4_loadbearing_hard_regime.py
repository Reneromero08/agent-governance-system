"""Harder-regime 80-pair Wall 4 benchmark on the 4277b8cf load-bearing Z/2^32Z tape C/AVX2 solver.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B wall4_loadbearing_hard_regime.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 repeat 80-pair hard-regime Wall 4 ablation on 4277b8cf load-bearing tape solver
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched native C/AVX2 load-bearing tape comparison answering COMPASS-20261214043212

Directly answers COMPASS-20261214043212 ("Cite 2dfb3b22 with the 80-pair result so readers can
distinguish the later tape revision. The repeat on the later source should have its own receipt."):
  - Extracts kikuchi_torus_avx2.c directly from committed revision 4277b8cf (exact SHA-256
    37f525d999589184..., load-bearing Z/2^32Z borrowed dirty tape for live T^n relaxation and
    +pi ProbSAT flips) into a disk-backed temp dir (cleaned up on exit), leaving live files untouched.
  - Repeats the exact 80 hard-regime matched pairs from wall4_native_hard_regime.py (2dfb3b22 receipt)
    across n=500 (p0 in {0.230, 0.220, 0.215, 0.210}) and n=800, 1000 (p0=0.230) under identical
    budgets (--mode coupled --max-cycles 4 --max-flips 5000, --torus-steps 0 vs 40).
  - Additionally tests --corrupt-tape and --skip-uncompute negative controls on hard n=500, p0=0.210
    to confirm the load-bearing tape fails closed under corruption/uncompute omission.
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
GEN_PY = PEER_DIR / "race_avx2_vs_kissat.py"
COMMIT_REF = "4277b8cf"
C_GIT_PATH = "THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/kikuchi_torus_avx2.c"
C_PIN_PREFIX = "37f525d999589184"
GEN_PIN = "9db3897abaecd2f5f09324657221a529c3c307d086c984f315713f1912cc8126"


def load_gen():
    assert hashlib.sha256(GEN_PY.read_bytes()).hexdigest() == GEN_PIN, "Generator pin mismatch"
    spec = importlib.util.spec_from_file_location("wall4_gen_lb", GEN_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wall4_gen_lb"] = mod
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


def run_arm(binary: Path, cnf_path: Path, n: int, m: int, start_seed: int, torus_steps: int, extra_flags=()) -> dict:
    cmd = [
        str(binary),
        str(cnf_path),
        "--mode", "coupled",
        "--seed", str(start_seed),
        "--max-cycles", "4",
        "--max-flips", "5000",
        "--torus-steps", str(torus_steps),
    ] + list(extra_flags)
    d = json.loads(subprocess.check_output(cmd, text=True))
    assert d["n"] == n and d["m"] == m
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

    # Extract exact 4277b8cf C source from Git object store (never touches live workspace C file)
    c_bytes = subprocess.check_output(["git", "show", f"{COMMIT_REF}:{C_GIT_PATH}"], cwd=str(HERE))
    c_sha = hashlib.sha256(c_bytes).hexdigest()
    assert c_sha.startswith(C_PIN_PREFIX), f"Expected {C_PIN_PREFIX}..., got {c_sha}"

    work = Path(tempfile.mkdtemp(prefix="_tmp_wall4_lb_", dir=str(HERE)))
    try:
        c_file = work / "kikuchi_torus_avx2_4277b8cf.c"
        c_file.write_bytes(c_bytes)
        binary = work / "coupled_lb_avx2"
        subprocess.run(
            ["gcc", "-pipe", "-O3", "-march=native", "-std=c99", "-Wall", "-Wextra", "-Werror", str(c_file), "-lm", "-o", str(binary)],
            check=True,
        )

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
        agg_both = agg_t40_only = agg_t0_only = agg_neither = 0
        sample_hard_cnf = None

        for rname, n, m, p0, inst_seeds, starts in regimes:
            rows = []
            s0_cnt = s40_cnt = pre0 = pre40 = 0
            both = t40_only = t0_only = neither = 0
            ms0_all, ms40_all = [], []
            idx = 0
            for iseed in inst_seeds:
                clauses, _ = gen.gen_barthel_3sat(n, m, p0, iseed)
                cnf = work / f"{rname}_{iseed}.cnf"
                gen.write_dimacs(str(cnf), n, clauses)
                if rname == "n500_p210" and sample_hard_cnf is None:
                    sample_hard_cnf = cnf
                for st in starts:
                    order = (0, 40) if idx % 2 == 0 else (40, 0)
                    pair = {}
                    for ts in order:
                        pair[ts] = run_arm(binary, cnf, n, m, st, ts)
                        assert pair[ts]["restored"], f"Tape restore failed on {rname} {iseed} ts={ts}"
                        total_runs += 1
                        total_restores += 1
                    r0, r40 = pair[0], pair[40]
                    ok0, ok40 = (r0["final_unsat"] == 0), (r40["final_unsat"] == 0)
                    s0_cnt += int(ok0)
                    s40_cnt += int(ok40)
                    pre0 += int(r0["after_torus_unsat"] == 0)
                    pre40 += int(r40["after_torus_unsat"] == 0)
                    ms0_all.append(r0["total_ms"])
                    ms40_all.append(r40["total_ms"])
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
            results[rname] = {
                "n": n, "m": m, "p0": p0, "n_pairs": n_pairs,
                "solved_t0": f"{s0_cnt}/{n_pairs}", "solved_t40": f"{s40_cnt}/{n_pairs}",
                "prelocal_t0": f"{pre0}/{n_pairs}", "prelocal_t40": f"{pre40}/{n_pairs}",
                "concordance": {"both": both, "t40_only": t40_only, "t0_only": t0_only, "neither": neither, "mcnemar_p": round(p_val, 6)},
                "median_ms_all": {"t0": round(statistics.median(ms0_all), 2), "t40": round(statistics.median(ms40_all), 2)},
                "rows": rows,
            }
            print(
                f"[Wall4-LB] {rname:11s} t0={s0_cnt:2d}/{n_pairs} (pre={pre0:2d}) "
                f"t40={s40_cnt:2d}/{n_pairs} (pre={pre40:2d}) "
                f"conc=(both={both},40only={t40_only},0only={t0_only},p={p_val:.4f}) "
                f"med_ms=({results[rname]['median_ms_all']['t0']}/{results[rname]['median_ms_all']['t40']})",
                flush=True,
            )

        # Negative controls on the load-bearing tape (--corrupt-tape and --skip-uncompute)
        neg_controls = {}
        assert sample_hard_cnf is not None
        for flag in ("--corrupt-tape", "--skip-uncompute"):
            ctrl = run_arm(binary, sample_hard_cnf, 500, 2907, 101, 40, extra_flags=(flag,))
            neg_controls[flag] = {
                "final_unsat": ctrl["final_unsat"],
                "catalytic_sha256_restored": ctrl["restored"],
            }
            print(f"[Wall4-LB-Ctrl] {flag:18s} unsat={ctrl['final_unsat']} restored={ctrl['restored']}", flush=True)

        agg_p = mcnemar_p(agg_t40_only, agg_t0_only)
        out = {
            "benchmark": "wall4_loadbearing_4277b8cf_hard_regime",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "prior_receipt_commit": "2dfb3b22",
            "tested_commit": COMMIT_REF,
            "c_source_sha256": c_sha,
            "generator_sha256": GEN_PIN,
            "catalytic_sha256_restorations": f"{total_restores}/{total_runs}",
            "load_bearing_negative_controls": neg_controls,
            "aggregate_concordance": {
                "total_pairs": agg_both + agg_t40_only + agg_t0_only + agg_neither,
                "both": agg_both, "t40_only": agg_t40_only, "t0_only": agg_t0_only,
                "neither": agg_neither, "mcnemar_two_sided_p": round(agg_p, 6),
            },
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "regimes": results,
        }
        out_path = HERE / "wall4_loadbearing_hard_results.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Wall4-LB DONE] c_sha={c_sha[:16]} agg=(both={agg_both}, t40_only={agg_t40_only}, "
            f"t0_only={agg_t0_only}, neither={agg_neither}, p={agg_p:.4f}) restore={total_restores}/{total_runs} ({out['elapsed_s']}s)",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
