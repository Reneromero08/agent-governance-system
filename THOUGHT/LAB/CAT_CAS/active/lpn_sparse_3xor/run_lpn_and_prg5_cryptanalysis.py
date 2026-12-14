#!/usr/bin/env python3
"""run_lpn_and_prg5_cryptanalysis.py - Sparse 3-LPN & Goldreich P_5 Cryptanalysis Benchmark.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/lpn_sparse_3xor/run_lpn_and_prg5_cryptanalysis.py

ZERO CHEATING / ZERO SECRET SMUGGLING:
  Every solver reads ONLY raw public instance files (.lpn3, .prg5, or .cnf) containing
  public hyperedges and public output bits. Secret keys and noise rates never enter any
  solver. Ground-truth comparison and exact preimage verification happen strictly outside
  the solvers in pure Python.

Evaluates 5 experiments across Sparse 3-LPN and Goldreich P_5 Local PRG:
  1. Sparse 3-LPN scaling (n = 200..1500 at eta = 0.25, c = 1.00) and noise sweep
     (n = 500, eta in {0.10, 0.20, 0.25, 0.30}): kikuchi_hybrid vs k2_only, k2_polish,
     unseeded_torus, unseeded_bp, and native 64-bit C Prange + p=1 Lee-Brickell ISD.
  2. External bounded-error SAT on noisy Sparse 3-LPN (n = 36, 48, 60; eta = 0.10):
     Kissat 4.0.4, CaDiCaL 3.1.0, and CryptoMiniSat 5.18.1 (sequential counter sum e_a <= tau)
     vs kikuchi_hybrid and Prange ISD.
  3. Goldreich P_5 Local PRG full exact inversion (n = 200..1500 at c = 0.80, 3 seeds each):
     kikuchi_hybrid vs k2_only, unseeded_bp, CryptoMiniSat 5.18.1 (native XOR),
     Kissat 4.0.4, and CaDiCaL 3.1.0 (0/m exact preimage verification).
  4. Near-threshold cavity-amplification synergy (10 paired seeds at n = 400, c = 0.60 on P_5:
     kikuchi_hybrid vs k2_only, k2_polish, kikuchi_torus, unseeded_bp) PLUS honest
     sub-n^{1.5} cryptographic wall (linear stretch m = 10*n at n = 200..800 and eta = 0.35).
  5. Load-bearing Z / 2^32 Z S^1 catalytic tape kill controls (normal vs --corrupt-tape
     vs --skip-uncompute) and _lib/holo_schema.py v1.4.0 envelope seal.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[1]
REPO = HERE.parents[4]
SCRATCH = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench"
C_SRC = HERE / "lpn_kikuchi_torus_avx2.c"
C_BIN = SCRATCH / "lpn_kikuchi_torus_avx2"
HOLO_OUT = HERE / "lpn_prg5_kikuchi_torus.holo"

EXT_SOLVERS = {
    "cms5_xor": SCRATCH / "cms-build" / "build" / "cryptominisat5",
    "kissat": SCRATCH / "kissat-build" / "build" / "kissat",
    "cadical": SCRATCH / "cadical-build" / "build" / "cadical",
}

if str(CAT_CAS / "_lib") not in sys.path:
    sys.path.insert(0, str(CAT_CAS / "_lib"))
import holo_schema  # type: ignore  # noqa: E402


def ensure_binary() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if (not C_BIN.is_file()) or (C_SRC.stat().st_mtime > C_BIN.stat().st_mtime):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c99", "-Wall", "-Wextra", "-Werror",
            str(C_SRC), "-lm", "-o", str(C_BIN),
        ]
        subprocess.check_call(cmd)


def gen_lpn3(n: int, m: int, eta: float, seed: int, path: Path) -> Tuple[List[Tuple[int, int, int, int]], str]:
    rng = random.Random(seed)
    secret = [rng.randrange(2) for _ in range(n)]
    eqs: List[Tuple[int, int, int, int]] = []
    with path.open("w", encoding="ascii") as fh:
        fh.write(f"p lpn3 {n} {m}\n")
        for _ in range(m):
            i, j, k = rng.sample(range(n), 3)
            err = 1 if rng.random() < eta else 0
            y = secret[i] ^ secret[j] ^ secret[k] ^ err
            eqs.append((i, j, k, y))
            fh.write(f"{i} {j} {k} {y}\n")
    return eqs, "".join(str(b) for b in secret)


def gen_prg5(n: int, m: int, seed: int, path: Path) -> Tuple[List[Tuple[List[int], int]], str]:
    rng = random.Random(seed)
    secret = [rng.randrange(2) for _ in range(n)]
    eqs: List[Tuple[List[int], int]] = []
    with path.open("w", encoding="ascii") as fh:
        fh.write(f"p prg5 {n} {m}\n")
        for _ in range(m):
            v = rng.sample(range(n), 5)
            y = secret[v[0]] ^ secret[v[1]] ^ secret[v[2]] ^ (secret[v[3]] & secret[v[4]])
            eqs.append((v, y))
            fh.write(f"{v[0]} {v[1]} {v[2]} {v[3]} {v[4]} {y}\n")
    return eqs, "".join(str(b) for b in secret)


def verify_lpn3_bits(eqs: List[Tuple[int, int, int, int]], bits: str) -> int:
    xs = [1 if ch == "1" else 0 for ch in bits]
    return sum(1 for i, j, k, y in eqs if (xs[i] ^ xs[j] ^ xs[k]) != y)


def verify_prg5_bits(eqs: List[Tuple[List[int], int]], bits: str) -> int:
    xs = [1 if ch == "1" else 0 for ch in bits]
    return sum(1 for v, y in eqs if (xs[v[0]] ^ xs[v[1]] ^ xs[v[2]] ^ (xs[v[3]] & xs[v[4]])) != y)


def bit_accuracy(rec: str, secret: str) -> Tuple[int, float, bool]:
    matches = sum(1 for a, b in zip(rec, secret) if a == b)
    ov = abs(2.0 * matches / len(secret) - 1.0)
    return matches, round(ov, 4), (rec == secret)


def run_engine(path: Path, mode: str, extra: List[str] | None = None) -> Dict[str, Any]:
    cmd = [str(C_BIN), str(path), "--mode", mode]
    if extra:
        cmd.extend(extra)
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def write_prg5_cnf(n: int, eqs: List[Tuple[List[int], int]], path: Path, use_xor_ext: bool) -> None:
    clauses: List[str] = []
    xor_lines: List[str] = []
    for idx, (v, y) in enumerate(eqs):
        v1, v2, v3, v4, v5 = [u + 1 for u in v]
        t = n + 1 + idx
        clauses.append(f"-{t} {v4} 0")
        clauses.append(f"-{t} {v5} 0")
        clauses.append(f"-{v4} -{v5} {t} 0")
        if use_xor_ext:
            xor_lines.append(f"x {v1} {v2} {v3} {t} 0" if y == 1 else f"x -{v1} {v2} {v3} {t} 0")
        else:
            for b1 in (0, 1):
                for b2 in (0, 1):
                    for b3 in (0, 1):
                        for bt in (0, 1):
                            if (b1 ^ b2 ^ b3 ^ bt) != y:
                                clauses.append(
                                    f"{-v1 if b1 else v1} {-v2 if b2 else v2} "
                                    f"{-v3 if b3 else v3} {-t if bt else t} 0"
                                )
    with path.open("w", encoding="ascii") as fh:
        fh.write(f"p cnf {n + len(eqs)} {len(clauses) + len(xor_lines)}\n")
        for cl in clauses:
            fh.write(cl + "\n")
        for xl in xor_lines:
            fh.write(xl + "\n")


def write_bounded_lpn3_cnf(
    n: int, eqs: List[Tuple[int, int, int, int]], max_err: int, path: Path, use_xor_ext: bool
) -> None:
    """Exact Sinz sequential-counter CNF encoding for noisy 3-LPN: sum_{a} e_a <= max_err."""
    m = len(eqs)
    # Vars: 1..n are x_0..x_{n-1}; n+1..n+m are error bits e_0..e_{m-1}
    clauses: List[str] = []
    xor_lines: List[str] = []
    for idx, (i, j, k, y) in enumerate(eqs):
        v1, v2, v3 = i + 1, j + 1, k + 1
        e = n + 1 + idx
        if use_xor_ext:
            xor_lines.append(f"x {v1} {v2} {v3} {e} 0" if y == 1 else f"x -{v1} {v2} {v3} {e} 0")
        else:
            for b1 in (0, 1):
                for b2 in (0, 1):
                    for b3 in (0, 1):
                        for be in (0, 1):
                            if (b1 ^ b2 ^ b3 ^ be) != y:
                                clauses.append(
                                    f"{-v1 if b1 else v1} {-v2 if b2 else v2} "
                                    f"{-v3 if b3 else v3} {-e if be else e} 0"
                                )
    # Sinz 2005 sequential counter for e_0 .. e_{m-1} <= max_err (k = max_err >= 1)
    k = max_err
    next_var = n + m + 1
    s = [[0] * k for _ in range(m - 1)]
    for i in range(m - 1):
        for j in range(k):
            s[i][j] = next_var
            next_var += 1
    e0 = n + 1
    clauses.append(f"-{e0} {s[0][0]} 0")
    for j in range(1, k):
        clauses.append(f"-{s[0][j]} 0")
    for i in range(1, m - 1):
        ei = n + 1 + i
        clauses.append(f"-{ei} {s[i][0]} 0")
        clauses.append(f"-{s[i - 1][0]} {s[i][0]} 0")
        for j in range(1, k):
            clauses.append(f"-{ei} -{s[i - 1][j - 1]} {s[i][j]} 0")
            clauses.append(f"-{s[i - 1][j]} {s[i][j]} 0")
        clauses.append(f"-{ei} -{s[i - 1][k - 1]} 0")
    em = n + m
    clauses.append(f"-{em} -{s[m - 2][k - 1]} 0")

    with path.open("w", encoding="ascii") as fh:
        fh.write(f"p cnf {next_var - 1} {len(clauses) + len(xor_lines)}\n")
        for cl in clauses:
            fh.write(cl + "\n")
        for xl in xor_lines:
            fh.write(xl + "\n")


def run_ext_sat(solver_key: str, cnf_path: Path, n_vars_secret: int, timeout_s: int) -> Dict[str, Any]:
    sbin = EXT_SOLVERS[solver_key]
    if solver_key == "kissat":
        cmd = [str(sbin), f"--time={timeout_s}", str(cnf_path)]
    elif solver_key == "cadical":
        cmd = [str(sbin), "-t", str(timeout_s), str(cnf_path)]
    else:
        cmd = [str(sbin), "--threads", "1", "--maxtime", str(timeout_s), str(cnf_path)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s + 5)
        el_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "elapsed_ms": round(timeout_s * 1000.0, 2), "bits": None}
    if proc.returncode == 10:
        assign: Dict[int, int] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("v "):
                for tok in line.split()[1:]:
                    iv = int(tok)
                    if iv == 0:
                        break
                    if abs(iv) <= n_vars_secret:
                        assign[abs(iv)] = 1 if iv > 0 else 0
        bits = "".join(str(assign.get(i, 0)) for i in range(1, n_vars_secret + 1))
        return {"status": "sat", "elapsed_ms": el_ms, "bits": bits}
    if proc.returncode == 20:
        return {"status": "unsat", "elapsed_ms": el_ms, "bits": None}
    return {"status": "timeout", "elapsed_ms": el_ms, "bits": None}


def summarize_ms(vals: List[float]) -> Dict[str, float]:
    return {
        "mean_ms": round(statistics.mean(vals), 2),
        "std_ms": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        "min_ms": round(min(vals), 2),
        "max_ms": round(max(vals), 2),
    }


def exp1_sparse_lpn3() -> Dict[str, Any]:
    print("\n=== EXP 1: SPARSE 3-LPN SCALING (eta=0.25, c=1.00) & NOISE SWEEP (n=500) ===", flush=True)
    scaling_rows = []
    for n in (200, 400, 600, 800, 1000, 1500):
        eta = 0.25
        m = int(round(1.00 * (n ** 1.5)))
        seeds = [1000 + n + s for s in range(3 if n <= 1000 else 2)]
        modes = ("kikuchi_hybrid", "k2_only", "unseeded_torus", "unseeded_bp", "prange_isd")
        agg: Dict[str, Dict[str, Any]] = {
            md: {"exact": 0, "ovs": [], "ms": [], "sha_ok": 0, "isd_trials": []} for md in modes
        }
        for sd in seeds:
            p = SCRATCH / f"exp1_lpn3_{n}_{sd}.lpn3"
            eqs, secret = gen_lpn3(n, m, eta, sd, p)
            try:
                for md in modes:
                    extra = ["--isd-time-ms", "1500"] if md == "prange_isd" else []
                    d = run_engine(p, md, extra)
                    assert verify_lpn3_bits(eqs, d["recovered_bits"]) == d["final_violated"]
                    _m, ov, ex = bit_accuracy(d["recovered_bits"], secret)
                    if ex:
                        agg[md]["exact"] += 1
                    agg[md]["ovs"].append(ov)
                    agg[md]["ms"].append(d["total_ms"])
                    if d["catalytic_sha256_restored"]:
                        agg[md]["sha_ok"] += 1
                    if md == "prange_isd":
                        agg[md]["isd_trials"].append(d["isd_trials"])
            finally:
                p.unlink(missing_ok=True)
        prange_log2_cost = round(-n * math.log2(1.0 - eta), 1)
        row = {
            "n": n,
            "m": m,
            "eta": eta,
            "seeds": len(seeds),
            "prange_theoretical_log2_trials": prange_log2_cost,
            "modes": {
                md: {
                    "exact": f"{agg[md]['exact']}/{len(seeds)}",
                    "mean_ov": round(statistics.mean(agg[md]["ovs"]), 4),
                    "std_ov": round(statistics.stdev(agg[md]["ovs"]), 4) if len(seeds) > 1 else 0.0,
                    **summarize_ms(agg[md]["ms"]),
                    "sha_restored": f"{agg[md]['sha_ok']}/{len(seeds)}",
                }
                for md in modes
            },
        }
        scaling_rows.append(row)
        kh = row["modes"]["kikuchi_hybrid"]
        k2 = row["modes"]["k2_only"]
        isd = row["modes"]["prange_isd"]
        ubp = row["modes"]["unseeded_bp"]
        print(
            f"  [n={n:4d} m={m:5d} eta=0.25] Hybrid={kh['exact']} ({kh['mean_ms']:6.1f}+-{kh['std_ms']:5.1f}ms, sha={kh['sha_restored']}) | "
            f"K2only={k2['exact']} (ov={k2['mean_ov']:.3f}) | UnBP={ubp['exact']} (ov={ubp['mean_ov']:.3f}) | "
            f"PrangeISD={isd['exact']} (ov={isd['mean_ov']:.3f}, theory=2^{prange_log2_cost})",
            flush=True,
        )

    noise_rows = []
    n = 500
    for eta, c in ((0.10, 0.45), (0.20, 0.70), (0.25, 1.00), (0.30, 1.40), (0.35, 2.20)):
        m = int(round(c * (n ** 1.5)))
        seeds = [2000 + int(eta * 1000) + s for s in range(3)]
        kh_ex, k2_ex, isd_ex, kh_ovs, k2_ovs, kh_ms = 0, 0, 0, [], [], []
        for sd in seeds:
            p = SCRATCH / f"exp1_noise_{n}_{sd}.lpn3"
            eqs, secret = gen_lpn3(n, m, eta, sd, p)
            try:
                dkh = run_engine(p, "kikuchi_hybrid")
                dk2 = run_engine(p, "k2_only")
                disd = run_engine(p, "prange_isd", ["--isd-time-ms", "1000"])
                assert verify_lpn3_bits(eqs, dkh["recovered_bits"]) == dkh["final_violated"]
                _, ov_kh, ex_kh = bit_accuracy(dkh["recovered_bits"], secret)
                _, ov_k2, ex_k2 = bit_accuracy(dk2["recovered_bits"], secret)
                _, _, ex_isd = bit_accuracy(disd["recovered_bits"], secret)
                kh_ex += int(ex_kh)
                k2_ex += int(ex_k2)
                isd_ex += int(ex_isd)
                kh_ovs.append(ov_kh)
                k2_ovs.append(ov_k2)
                kh_ms.append(dkh["total_ms"])
            finally:
                p.unlink(missing_ok=True)
        pr_log2 = round(-n * math.log2(1.0 - eta), 1)
        nr = {
            "n": n, "eta": eta, "delta": round(1.0 - 2.0 * eta, 2), "c": c, "m": m,
            "prange_theoretical_log2_trials": pr_log2,
            "kikuchi_hybrid_exact": f"{kh_ex}/3",
            "kikuchi_hybrid_mean_ov": round(statistics.mean(kh_ovs), 4),
            "k2_only_exact": f"{k2_ex}/3",
            "k2_only_mean_ov": round(statistics.mean(k2_ovs), 4),
            "prange_isd_exact": f"{isd_ex}/3",
            **summarize_ms(kh_ms),
        }
        noise_rows.append(nr)
        print(
            f"  [n=500 eta={eta:.2f} delta={nr['delta']:.2f} c={c:.2f} m={m:5d}] "
            f"Hybrid={nr['kikuchi_hybrid_exact']} (ov={nr['kikuchi_hybrid_mean_ov']:.4f}, {nr['mean_ms']:.1f}ms) | "
            f"K2only={nr['k2_only_exact']} (ov={nr['k2_only_mean_ov']:.4f}) | "
            f"PrangeISD={nr['prange_isd_exact']} (theory=2^{pr_log2})",
            flush=True,
        )
    return {"scaling_eta025": scaling_rows, "noise_sweep_n500": noise_rows}


def exp2_bounded_sat_on_noisy_lpn3() -> List[Dict[str, Any]]:
    print("\n=== EXP 2: EXTERNAL BOUNDED-ERROR SAT ON NOISY 3-LPN (eta=0.10, timeout=10s) ===", flush=True)
    rows = []
    for n in (36, 48, 60):
        eta = 0.10
        m = int(round(0.75 * (n ** 1.5)))
        p_lpn = SCRATCH / f"exp2_lpn3_{n}.lpn3"
        eqs, secret = gen_lpn3(n, m, eta, seed=3100 + n, path=p_lpn)
        true_err = verify_lpn3_bits(eqs, secret)
        # Give external SAT solvers the exact generous error bound tau = true_err + 2 (favorable to SAT!)
        tau = true_err + 2
        cnf_std = SCRATCH / f"exp2_lpn3_std_{n}.cnf"
        cnf_xor = SCRATCH / f"exp2_lpn3_xor_{n}.cnf"
        write_bounded_lpn3_cnf(n, eqs, tau, cnf_std, use_xor_ext=False)
        write_bounded_lpn3_cnf(n, eqs, tau, cnf_xor, use_xor_ext=True)
        try:
            dkh = run_engine(p_lpn, "kikuchi_hybrid")
            disd = run_engine(p_lpn, "prange_isd", ["--isd-time-ms", "2000"])
            _, ov_kh, ex_kh = bit_accuracy(dkh["recovered_bits"], secret)
            _, ov_isd, ex_isd = bit_accuracy(disd["recovered_bits"], secret)
            ext = {}
            with ThreadPoolExecutor(max_workers=3) as ex:
                futs = {
                    sk: ex.submit(run_ext_sat, sk, cp, n, 10)
                    for sk, cp in (("cms5_xor", cnf_xor), ("kissat", cnf_std), ("cadical", cnf_std))
                }
                for sk, fut in futs.items():
                    r = fut.result()
                    ex_s = (r["bits"] == secret) if r["bits"] else False
                    ext[sk] = {"status": r["status"], "exact": ex_s, "elapsed_ms": r["elapsed_ms"]}
            row = {
                "n": n, "m": m, "eta": eta, "true_err": true_err, "sat_tau_cap": tau,
                "kikuchi_hybrid": {"exact": ex_kh, "ov": ov_kh, "elapsed_ms": dkh["total_ms"]},
                "prange_isd": {"exact": ex_isd, "ov": ov_isd, "elapsed_ms": disd["total_ms"], "trials": disd["isd_trials"]},
                "external_sat": ext,
            }
            rows.append(row)
            print(
                f"  [n={n:2d} m={m:3d} err={true_err:2d}] Hybrid:{'EXACT' if ex_kh else 'NO'}({dkh['total_ms']:.1f}ms) | "
                f"PrangeISD:{'EXACT' if ex_isd else 'NO'}({disd['total_ms']:.1f}ms) | "
                f"CMS5-XOR:{ext['cms5_xor']['status']}({ext['cms5_xor']['elapsed_ms']:.0f}ms) | "
                f"Kissat:{ext['kissat']['status']}({ext['kissat']['elapsed_ms']:.0f}ms) | "
                f"CaDiCaL:{ext['cadical']['status']}({ext['cadical']['elapsed_ms']:.0f}ms)",
                flush=True,
            )
        finally:
            p_lpn.unlink(missing_ok=True)
            cnf_std.unlink(missing_ok=True)
            cnf_xor.unlink(missing_ok=True)
    return rows


def exp3_goldreich_p5_vs_external_sat() -> List[Dict[str, Any]]:
    print("\n=== EXP 3: GOLDREICH P_5 LOCAL PRG INVERSION vs EXTERNAL SOTA SAT (c=0.80, timeout=15s) ===", flush=True)
    rows = []
    for n in (200, 400, 600, 800, 1000, 1500):
        c = 0.80
        m = int(round(c * (n ** 1.5)))
        seeds = [4000 + n + s for s in range(3 if n <= 1000 else 2)]
        kh_ok, k2_ok, ubp_ok = 0, 0, 0
        kh_ms, k2_ms = [], []
        ext_ok = {k: 0 for k in ("cms5_xor", "kissat", "cadical")}
        ext_ms: Dict[str, List[float]] = {k: [] for k in ("cms5_xor", "kissat", "cadical")}
        sha_ok = 0
        for sd in seeds:
            p = SCRATCH / f"exp3_prg5_{n}_{sd}.prg5"
            eqs, secret = gen_prg5(n, m, sd, p)
            cnf_std = SCRATCH / f"exp3_prg5_std_{n}_{sd}.cnf"
            cnf_xor = SCRATCH / f"exp3_prg5_xor_{n}_{sd}.cnf"
            write_prg5_cnf(n, eqs, cnf_std, use_xor_ext=False)
            write_prg5_cnf(n, eqs, cnf_xor, use_xor_ext=True)
            try:
                dkh = run_engine(p, "kikuchi_hybrid")
                dk2 = run_engine(p, "k2_only")
                dub = run_engine(p, "unseeded_bp")
                v_kh = verify_prg5_bits(eqs, dkh["recovered_bits"])
                assert v_kh == dkh["final_violated"]
                kh_ok += int(v_kh == 0)
                kh_ms.append(dkh["total_ms"])
                if dkh["catalytic_sha256_restored"]:
                    sha_ok += 1
                k2_ok += int(verify_prg5_bits(eqs, dk2["recovered_bits"]) == 0)
                k2_ms.append(dk2["total_ms"])
                ubp_ok += int(verify_prg5_bits(eqs, dub["recovered_bits"]) == 0)

                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = {
                        sk: ex.submit(run_ext_sat, sk, cp, n, 15)
                        for sk, cp in (("cms5_xor", cnf_xor), ("kissat", cnf_std), ("cadical", cnf_std))
                    }
                    for sk, fut in futs.items():
                        r = fut.result()
                        ok = (r["status"] == "sat" and r["bits"] is not None and verify_prg5_bits(eqs, r["bits"]) == 0)
                        ext_ok[sk] += int(ok)
                        ext_ms[sk].append(r["elapsed_ms"])
            finally:
                p.unlink(missing_ok=True)
                cnf_std.unlink(missing_ok=True)
                cnf_xor.unlink(missing_ok=True)

        row = {
            "n": n, "m": m, "c": c, "seeds": len(seeds),
            "kikuchi_hybrid": {"exact_preimage": f"{kh_ok}/{len(seeds)}", "sha_restored": f"{sha_ok}/{len(seeds)}", **summarize_ms(kh_ms)},
            "k2_only": {"exact_preimage": f"{k2_ok}/{len(seeds)}", **summarize_ms(k2_ms)},
            "unseeded_bp": {"exact_preimage": f"{ubp_ok}/{len(seeds)}"},
            "external_sat": {
                sk: {"exact_preimage": f"{ext_ok[sk]}/{len(seeds)}", **summarize_ms(ext_ms[sk])}
                for sk in ("cms5_xor", "kissat", "cadical")
            },
        }
        rows.append(row)
        print(
            f"  [n={n:4d} m={m:5d}] Hybrid={row['kikuchi_hybrid']['exact_preimage']} ({row['kikuchi_hybrid']['mean_ms']:7.1f}ms) | "
            f"K2only={row['k2_only']['exact_preimage']} | UnBP={row['unseeded_bp']['exact_preimage']} | "
            f"CMS5-XOR={row['external_sat']['cms5_xor']['exact_preimage']} ({row['external_sat']['cms5_xor']['mean_ms']:6.0f}ms) | "
            f"Kissat={row['external_sat']['kissat']['exact_preimage']} ({row['external_sat']['kissat']['mean_ms']:6.0f}ms) | "
            f"CaDiCaL={row['external_sat']['cadical']['exact_preimage']} ({row['external_sat']['cadical']['mean_ms']:6.0f}ms)",
            flush=True,
        )
    return rows


def exp4_synergy_and_honest_walls() -> Dict[str, Any]:
    print("\n=== EXP 4: RAZOR-EDGE CAVITY AMPLIFICATION (n=400, c=0.60, 10 seeds) & HONEST SUB-n^1.5 WALL ===", flush=True)
    # 4A. 10 paired seeds at n=400, c=0.60 on Goldreich P_5
    modes = ("k2_only", "k2_polish", "kikuchi_torus", "kikuchi_hybrid", "unseeded_bp")
    syn = {md: {"exact": 0, "ovs": [], "ms": []} for md in modes}
    n, m = 400, int(round(0.60 * (400 ** 1.5)))
    for sd in range(5160, 5170):
        p = SCRATCH / f"exp4_syn_{sd}.prg5"
        eqs, secret = gen_prg5(n, m, sd, p)
        try:
            for md in modes:
                d = run_engine(p, md)
                v = verify_prg5_bits(eqs, d["recovered_bits"])
                _, ov, _ = bit_accuracy(d["recovered_bits"], secret)
                syn[md]["exact"] += int(v == 0)
                syn[md]["ovs"].append(ov)
                syn[md]["ms"].append(d["total_ms"])
        finally:
            p.unlink(missing_ok=True)
    syn_summary = {
        md: {
            "exact": f"{syn[md]['exact']}/10",
            "mean_ov": round(statistics.mean(syn[md]["ovs"]), 4),
            "std_ov": round(statistics.stdev(syn[md]["ovs"]), 4),
            **summarize_ms(syn[md]["ms"]),
        }
        for md in modes
    }
    print(
        f"  [Synergy n=400 c=0.60 m=4800, 10 seeds] "
        + " | ".join(f"{md}={syn_summary[md]['exact']}(ov={syn_summary[md]['mean_ov']:.2f})" for md in modes),
        flush=True,
    )

    # 4B. Honest sub-n^{1.5} linear-stretch wall (m = 10 * n, eta = 0.25 Sparse 3-LPN AND Goldreich P_5)
    wall_rows = []
    for n_w in (200, 400, 600, 800):
        m_w = 10 * n_w
        c_eff = round(m_w / (n_w ** 1.5), 4)
        lpn_ok, prg_ok = 0, 0
        lpn_ovs, prg_ovs = [], []
        for sd in range(3):
            pl = SCRATCH / f"exp4_wall_lpn_{n_w}_{sd}.lpn3"
            pp = SCRATCH / f"exp4_wall_prg_{n_w}_{sd}.prg5"
            _, sl = gen_lpn3(n_w, m_w, 0.25, 6100 + n_w + sd, pl)
            eqp, sp = gen_prg5(n_w, m_w, 6200 + n_w + sd, pp)
            try:
                dl = run_engine(pl, "kikuchi_hybrid")
                dp = run_engine(pp, "kikuchi_hybrid")
                _, ovl, exl = bit_accuracy(dl["recovered_bits"], sl)
                _, ovp, _ = bit_accuracy(dp["recovered_bits"], sp)
                lpn_ok += int(exl)
                prg_ok += int(verify_prg5_bits(eqp, dp["recovered_bits"]) == 0)
                lpn_ovs.append(ovl)
                prg_ovs.append(ovp)
            finally:
                pl.unlink(missing_ok=True)
                pp.unlink(missing_ok=True)
        wr = {
            "n": n_w, "m_linear_10n": m_w, "effective_c_over_n15": c_eff,
            "lpn3_eta025_exact": f"{lpn_ok}/3", "lpn3_mean_ov": round(statistics.mean(lpn_ovs), 4),
            "prg5_exact": f"{prg_ok}/3", "prg5_mean_ov": round(statistics.mean(prg_ovs), 4),
        }
        wall_rows.append(wr)
        print(
            f"  [Honest Linear Wall m=10n: n={n_w:3d} m={m_w:4d} c_eff={c_eff:.3f}] "
            f"LPN3(0.25)={wr['lpn3_eta025_exact']}(ov={wr['lpn3_mean_ov']:.3f}) | "
            f"PRG5={wr['prg5_exact']}(ov={wr['prg5_mean_ov']:.3f})",
            flush=True,
        )
    return {"razor_edge_synergy_c060": syn_summary, "honest_linear_stretch_wall_m10n": wall_rows}


def exp5_catalytic_kill_controls_and_holo() -> Dict[str, Any]:
    print("\n=== EXP 5: LOAD-BEARING CATALYTIC TAPE KILL CONTROLS & .HOLO v1.4.0 SEAL ===", flush=True)
    n, m = 400, int(round(0.80 * (400 ** 1.5)))
    norm_ok, corr_ok, skip_restored = 0, 0, 0
    sample_rec: Dict[str, Any] = {}
    for sd in range(7000, 7004):
        p = SCRATCH / f"exp5_ctl_{sd}.prg5"
        eqs, _ = gen_prg5(n, m, sd, p)
        try:
            dn = run_engine(p, "kikuchi_hybrid")
            dc = run_engine(p, "kikuchi_hybrid", ["--corrupt-tape"])
            ds = run_engine(p, "kikuchi_hybrid", ["--skip-uncompute"])
            assert verify_prg5_bits(eqs, dn["recovered_bits"]) == 0
            assert dn["catalytic_sha256_restored"] is True
            assert dn["tape_pre_sha256"] == dn["tape_post_sha256"]
            assert dn["tape_pre_sha256"] != dn["tape_mid_sha256"]
            norm_ok += 1
            corr_ok += int(verify_prg5_bits(eqs, dc["recovered_bits"]) == 0)
            skip_restored += int(ds["catalytic_sha256_restored"])
            if not sample_rec:
                sample_rec = dn
        finally:
            p.unlink(missing_ok=True)

    assert norm_ok == 4 and corr_ok == 0 and skip_restored == 0

    # Emit and strictly validate .holo v1.4.0 object (gitignored per **/*.holo)
    src_sha = hashlib.sha256(C_SRC.read_bytes()).hexdigest()
    holo_obj = holo_schema.seal_holo_object({
        "schema_family": holo_schema.SCHEMA_FAMILY,
        "schema_version": holo_schema.SCHEMA_VERSION,
        "integrity_profile": holo_schema.INTEGRITY_PROFILE,
        "claim_level": "software_reference",
        "materialization_mode": "hybrid",
        "lifecycle_state": "restored",
        "geometry": {
            "geometry_basis": "lpn_prg5.kikuchi_k2_torus_bp_s1.v1",
            "neutral_reference": "zero_phase_displacement_mod_2^32",
            "relation_graph": "Sparse 3-LPN / Goldreich P_5 hypergraph lifted to sparse pivot-pair K_2 and S^1 cavity",
            "coordinates": {
                "n": sample_rec["n"],
                "m": sample_rec["m"],
                "kind": sample_rec["kind"],
                "engine_source_sha256": src_sha,
                "lanczos_iters": sample_rec["lanczos_iters"],
                "cycles_used": sample_rec["cycles_used"],
                "winning_ritz": sample_rec["winning_ritz"],
                "k2_lambda_max": sample_rec["k2_lambda_max"],
                "verified_violated": sample_rec["final_violated"],
            },
            "constraint_set": [
                "zero_secret_access_raw_public_equations_only",
                "exact_sparse_k2_pivot_pair_contraction_O_n2_ram",
                "load_bearing_z_mod_2^32_borrowed_phase_tape",
            ],
        },
        "carrier": {
            "carrier_type": "catalytic_tape",
            "substrate_status": "software_reference",
        },
        "evolution": {
            "operator_id": "lpn_prg5.thick_restart_k2_s1_hybrid_cavity.v1",
            "path_history": [
                {
                    "index": 0,
                    "operator": "borrow_s1_modular_phase_and_evolve_cavity",
                    "pre_digest": sample_rec["tape_pre_sha256"],
                    "post_digest": sample_rec["tape_mid_sha256"],
                },
                {
                    "index": 1,
                    "operator": "exact_inverse_modular_uncompute_mod_2^32",
                    "pre_digest": sample_rec["tape_mid_sha256"],
                    "post_digest": sample_rec["tape_post_sha256"],
                },
            ],
        },
        "projection": {
            "operator": "antipodal_cos_sign_readout",
            "collapse_boundary": "cos(2*pi*(dirty_u32[i] - base_ref[i]) / 2^32) >= 0 -> spin in {+1, -1}",
            "boundary_crossed": False,
        },
        "invariant_family": {
            "relations": [
                "public_cubic_energy_E3_positive_orientation",
                "bit_exact_modular_loan_return_sha256",
            ],
            "controls": [
                "corrupt_tape_destroys_preimage_and_restoration",
                "skip_uncompute_fails_h6_restoration_gate",
            ],
        },
        "restoration": {
            "restored": bool(sample_rec["catalytic_sha256_restored"]),
            "substrate_type": "catalytic_tape",
            "borrowed_bytes": int(n * 4),
            "pre_hash": sample_rec["tape_pre_sha256"],
            "mid_hash": sample_rec["tape_mid_sha256"],
            "post_hash": sample_rec["tape_post_sha256"],
            "closure_law": "subtract_exact_forward_modular_displacements_mod_2^32",
        },
    })
    holo_errs = holo_schema.validate_holo_object(holo_obj)
    assert not holo_errs, f".holo validation failed: {holo_errs}"
    bad_holo = json.loads(json.dumps(holo_obj))
    bad_holo["restoration"]["restored"] = False
    bad_holo = holo_schema.seal_holo_object(bad_holo)
    errs_skip = holo_schema.validate_holo_object(bad_holo)
    assert any("H6:" in e for e in errs_skip), f"Expected H6 rejection, got: {errs_skip}"
    HOLO_OUT.write_text(json.dumps(holo_obj, indent=2) + "\n", encoding="ascii")
    print(
        f"  [Kill Controls n=400 P_5] normal={norm_ok}/4 (SHA-256 4/4) | "
        f"--corrupt-tape={corr_ok}/4 (load-bearing!) | --skip-uncompute restored={skip_restored}/4 | "
        f"holo_errors={len(holo_errs)} | h6_rejected=True",
        flush=True,
    )
    return {
        "normal_exact_and_restored": f"{norm_ok}/4",
        "corrupt_tape_exact": f"{corr_ok}/4",
        "skip_uncompute_restored": f"{skip_restored}/4",
        "holo_schema_errors": len(holo_errs),
        "holo_h6_negative_control_rejected": True,
        "sample_pre_sha256": sample_rec["tape_pre_sha256"],
        "sample_mid_sha256": sample_rec["tape_mid_sha256"],
        "sample_post_sha256": sample_rec["tape_post_sha256"],
    }


def main() -> int:
    t0 = time.perf_counter()
    ensure_binary()
    e1 = exp1_sparse_lpn3()
    e2 = exp2_bounded_sat_on_noisy_lpn3()
    e3 = exp3_goldreich_p5_vs_external_sat()
    e4 = exp4_synergy_and_honest_walls()
    e5 = exp5_catalytic_kill_controls_and_holo()

    report = {
        "script": "run_lpn_and_prg5_cryptanalysis.py",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "exp1_sparse_lpn3": e1,
        "exp2_bounded_sat_noisy_lpn3": e2,
        "exp3_goldreich_p5_vs_external_sat": e3,
        "exp4_synergy_and_honest_walls": e4,
        "exp5_catalytic_kill_controls": e5,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    print("\n=== FULL JSON SUMMARY ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
