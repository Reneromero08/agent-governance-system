#!/usr/bin/env python3
"""
verify_and_analyze_n7.py

Independent pure-Python witness verifier and scaling-law analyzer for the
N7 P=NP continuous-phase / toroidal / holographic / GF(2) 3-SAT hill-climb.

1. Independently parses raw DIMACS .cnf files from corpus/ (zero C dependency).
2. Verifies 100% of witnesses in every *_witnesses.jsonl file:
   - Exact 0-UNSAT check across every raw clause.
   - Zero false positives on certified UNSAT controls.
   - Exact integer factorization check p * q == N (1 < p, q < N) on factoring_3sat.
3. Aggregates JSON benchmark outputs, computes solve rates, median wall-clock
   times, PAR-2 times, and fits empirical polynomial (n^b) vs exponential (2^(c*n))
   scaling laws with R^2 for every solver.
"""

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict


def load_dimacs(path):
    n = 0
    clauses = []
    cur = []
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("c"):
                continue
            if s.startswith("p"):
                parts = s.split()
                n = int(parts[2])
                continue
            for tok in s.split():
                lit = int(tok)
                if lit == 0:
                    if cur:
                        clauses.append(cur)
                        cur = []
                else:
                    cur.append(lit)
    if cur:
        clauses.append(cur)
    return n, clauses


def count_unsat_py(clauses, assign_str):
    unsat = 0
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit) - 1
            val = 1 if assign_str[v] == "+" else -1
            if (lit > 0 and val > 0) or (lit < 0 and val < 0):
                sat = True
                break
        if not sat:
            unsat += 1
    return unsat


def load_manifest(corpus_dir):
    manifest = {}
    with open(os.path.join(corpus_dir, "manifest.csv"), "r") as f:
        for row in csv.DictReader(f):
            row["size_param"] = int(row["size_param"])
            row["n"] = int(row["n"])
            row["m"] = int(row["m"])
            row["is_unsat"] = int(row["is_unsat"])
            row["N_fact"] = int(row["N_fact"])
            row["kp"] = int(row["kp"])
            row["kq"] = int(row["kq"])
            row["full_path"] = os.path.join(corpus_dir, row["rel_path"])
            manifest[row["id"]] = row
    return manifest


def verify_witnesses(corpus_dir, witness_files):
    manifest = load_manifest(corpus_dir)
    dimacs_cache = {}
    total = 0
    passed = 0
    failed = 0
    fact_verified = 0
    by_solver = defaultdict(lambda: {"ok": 0, "fail": 0, "fact_ok": 0})

    for wf in witness_files:
        if not os.path.exists(wf):
            continue
        with open(wf, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                total += 1
                solver = rec["solver"]
                iid = rec["id"]
                astr = rec["assign"]
                meta = manifest[iid]
                if meta["is_unsat"]:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {solver} emitted witness on UNSAT control {iid}!")
                    continue
                if iid not in dimacs_cache:
                    dimacs_cache[iid] = load_dimacs(meta["full_path"])
                n, clauses = dimacs_cache[iid]
                if len(astr) != n:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {solver} witness length mismatch on {iid}: {len(astr)} != {n}")
                    continue
                u = count_unsat_py(clauses, astr)
                if u != 0:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {solver} witness on {iid} has {u} UNSAT clauses!")
                    continue
                if meta["family"] == "factoring_3sat":
                    kp, kq, N = meta["kp"], meta["kq"], meta["N_fact"]
                    pv = sum((1 << i) for i in range(kp) if astr[i] == "+")
                    qv = sum((1 << j) for j in range(kq) if astr[kp + j] == "+")
                    if not (1 < pv < N and 1 < qv < N and pv * qv == N):
                        failed += 1
                        by_solver[solver]["fail"] += 1
                        print(f"[FAIL] {solver} factoring witness on {iid}: {pv}*{qv} != {N}!")
                        continue
                    fact_verified += 1
                    by_solver[solver]["fact_ok"] += 1
                passed += 1
                by_solver[solver]["ok"] += 1

    return {
        "total_checked": total,
        "passed": passed,
        "failed": failed,
        "factoring_verified": fact_verified,
        "by_solver": dict(by_solver),
    }


def linreg(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": r2}


def analyze_results(json_files):
    rows = []
    timeout_by_solver = {}
    for jf in json_files:
        if not os.path.exists(jf):
            continue
        with open(jf, "r") as f:
            data = json.load(f)
        tmo = data.get("timeout_sec", 0.5)
        for r in data.get("results", []):
            rows.append(r)
            timeout_by_solver[r["solver"]] = tmo

    grouped = defaultdict(list)
    solvers = []
    families = []
    for r in rows:
        if r["solver"] not in solvers:
            solvers.append(r["solver"])
        if r["family"] not in families:
            families.append(r["family"])
        grouped[(r["solver"], r["family"], r["size"])].append(r)

    summary = {}
    for fam in families:
        sizes = sorted({r["size"] for r in rows if r["family"] == fam})
        print(f"\n================ FAMILY: {fam} ================")
        hdr = f"{'Solver':<26} | " + " | ".join(f"{sz:>11}" for sz in sizes) + " | Total"
        print(hdr)
        print("-" * len(hdr))
        for sol in solvers:
            cells = []
            tot_ok = 0
            tot_n = 0
            for sz in sizes:
                items = grouped.get((sol, fam, sz), [])
                if not items:
                    cells.append(f"{'-':>11}")
                    continue
                ok = sum(x["solved"] for x in items)
                tot_ok += ok
                tot_n += len(items)
                solved_t = [x["time_sec"] for x in items if x["solved"]]
                if solved_t:
                    mt = statistics.median(solved_t)
                    cells.append(f"{ok:>2}/{len(items):<2} {mt*1e3:5.1f}m")
                else:
                    cells.append(f"{ok:>2}/{len(items):<2}   ---")
            print(f"{sol:<26} | " + " | ".join(cells) + f" | {tot_ok:>3}/{tot_n:<3}")

        # Fit scaling exponents on families with >= 3 sizes having >= 50% solve rate
        if fam != "unsat_ctrl":
            print(f"\n  [Scaling fits for {fam} on sizes with >=50% solve rate (median time T)]")
            for sol in solvers:
                pts_n, pts_logn, pts_logt, pts_log2t = [], [], [], []
                for sz in sizes:
                    items = grouped.get((sol, fam, sz), [])
                    if not items:
                        continue
                    ok = sum(x["solved"] for x in items)
                    if ok * 2 >= len(items) and ok > 0:
                        mt = max(statistics.median(x["time_sec"] for x in items if x["solved"]), 1e-6)
                        pts_n.append(float(sz))
                        pts_logn.append(math.log(float(sz)))
                        pts_logt.append(math.log(mt))
                        pts_log2t.append(math.log2(mt))
                if len(pts_n) >= 3:
                    poly = linreg(pts_logn, pts_logt)
                    expo = linreg(pts_n, pts_log2t)
                    print(
                        f"    {sol:<26} ({len(pts_n)} pts, max_sz={int(max(pts_n)):>4}): "
                        f"poly N^{poly['slope']:.3f} (R2={poly['r2']:.4f}) | "
                        f"exp 2^({expo['slope']:.5f}*N) (R2={expo['r2']:.4f})"
                    )
                    summary.setdefault(fam, {})[sol] = {
                        "n_pts": len(pts_n),
                        "max_size_50pct": int(max(pts_n)),
                        "poly_b": poly["slope"],
                        "poly_r2": poly["r2"],
                        "exp_c": expo["slope"],
                        "exp_r2": expo["r2"],
                    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--witnesses", nargs="*", default=[])
    ap.add_argument("--out-summary", default=None)
    args = ap.parse_args()

    res_files = []
    for p in args.results:
        res_files.extend(sorted(glob.glob(p)))
    wit_files = []
    for p in args.witnesses:
        wit_files.extend(sorted(glob.glob(p)))

    ver = None
    if wit_files:
        ver = verify_witnesses(args.corpus, wit_files)
        print(
            f"[INDEPENDENT VERIFIER] Checked {ver['total_checked']} witnesses: "
            f"PASS={ver['passed']}, FAIL={ver['failed']}, factoring_p*q=N_ok={ver['factoring_verified']}"
        )
        if ver["failed"] > 0:
            sys.exit(2)

    scal = analyze_results(res_files) if res_files else {}
    if args.out_summary:
        with open(args.out_summary, "w") as f:
            json.dump({"verification": ver, "scaling": scal}, f, indent=2)


if __name__ == "__main__":
    main()
