#!/usr/bin/env python3
"""
verify_n9a.py

Completely independent pure-Python witness verifier and evidence compiler for
Stage N9-A (GEN5 SAT & Sub-KS Spinodal Frontier). Zero C solver imports.

Verifies:
  1. Every SAT witness in every *_witnesses.jsonl across ALL suites:
       - corpus_n9a/ (134 CNFs: GEN5_PURE_NO_CDCL, GEN5_UNIFIED, KISSAT_4_0_4, GEN4)
       - corpus_n8a/ (130 CNFs: GEN5_PURE_NO_CDCL, GEN5_UNIFIED)
       - N7 corpus/ (288 CNFs) & corpus_extreme/ (139 CNFs: GEN5_PURE_NO_CDCL, GEN5_UNIFIED)
       - sub_ks_spinodal_n9a grid (regenerates each exact SplitMix64 Barthel CNF in Python!)
  2. Arbitrary-length raw DIMACS clause verification (exact 0-UNSAT clauses).
  3. Exact integer factorization check 1 < p, q < N and p * q == N on EVERY factoring witness.
  4. Strict soundness: ZERO SAT witnesses on UNSAT controls AND ZERO false UNSAT claims
     on SAT instances (false_pos == 0 in every benchmark JSON).
  5. Independent post-hoc planted-cluster overlap |q| > 0.5 calculation on spinodal/sub-KS.
  6. Compiles structured evidence_n9a.json combining all suites and the spinodal phase map.
"""

import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N7_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "n7_pnp_toroidal_3sat_hillclimb"))
N8A_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "n8a_sota_below_ks_sat"))

MASK64 = (1 << 64) - 1


def splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def splitmix64_u01(state):
    state, z = splitmix64_next(state)
    return state, (z >> 11) * (1.0 / 9007199254740992.0)


def gen_barthel_py(n, m, p0, seed):
    """Exact bit-for-bit Python mirror of gen_barthel_3sat in n9a_common.h."""
    st = seed & MASK64
    planted = [0] * n
    for v in range(n):
        st, z = splitmix64_next(st)
        planted[v] = 1 if (z & 1) else -1
    q1 = 0.5 + p0
    q2 = 0.5 - 2.0 * p0
    clauses = []
    for _ in range(m):
        st, z = splitmix64_next(st)
        v0 = z % n
        while True:
            st, z = splitmix64_next(st)
            v1 = z % n
            if v1 != v0:
                break
        while True:
            st, z = splitmix64_next(st)
            v2 = z % n
            if v2 != v0 and v2 != v1:
                break
        vs = [v0, v1, v2]
        st, u = splitmix64_u01(st)
        n_sat = 1 if u < q1 else (2 if u < q1 + q2 else 3)
        perm = [0, 1, 2]
        for i in (2, 1):
            st, z = splitmix64_next(st)
            j = z % (i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        cl = [0, 0, 0]
        for i in range(3):
            idx = perm[i]
            s = planted[vs[idx]] if i < n_sat else -planted[vs[idx]]
            cl[idx] = (vs[idx] + 1) if s > 0 else -(vs[idx] + 1)
        clauses.append(cl)
    return planted, clauses


def replay_planted_vector(n, seed):
    st = seed & MASK64
    pl = [0] * n
    for v in range(n):
        st, z = splitmix64_next(st)
        pl[v] = 1 if (z & 1) else -1
    return pl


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
            if s.startswith("%"):
                break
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


def parse_assign(astr):
    out = []
    for ch in astr:
        if ch in ("+", "1"):
            out.append(1)
        elif ch in ("-", "0"):
            out.append(-1)
        else:
            raise ValueError(f"Invalid assignment char: {ch!r}")
    return out


def count_unsat_py(clauses, assign):
    unsat = 0
    for cl in clauses:
        sat = False
        for lit in cl:
            val = assign[abs(lit) - 1]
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


def planted_seed_for_instance(suite_name, iid, meta):
    """Exact deterministic seed lookup for post-hoc overlap |q| measurement only."""
    fam = meta["family"]
    n = meta["n"]
    if suite_name == "corpus_n9a" and fam.startswith("spinodal_"):
        tag_map = {
            ("spinodal_p140", 1500): 1,
            ("spinodal_p155", 1500): 2,
            ("spinodal_p170", 1500): 3,
            ("spinodal_p185", 1500): 4,
            ("spinodal_p170", 800): 5,
            ("spinodal_p200", 800): 6,
            ("spinodal_p250", 800): 7,
        }
        key = (fam, n)
        if key in tag_map and "_i" in iid:
            idx = int(iid.rsplit("_i", 1)[1])
            return 0x9A00000000 + tag_map[key] * 1000000 + n * 100 + idx
    elif suite_name == "corpus_n8a" and fam.startswith("barthel_p"):
        pi_map = {"barthel_p105": 1, "barthel_p115": 2, "barthel_p125": 3, "barthel_p140": 4}
        if fam in pi_map and "_i" in iid:
            idx = int(iid.rsplit("_i", 1)[1])
            return 0x8A00000000 + pi_map[fam] * 1000000 + n * 100 + idx
    return None


def verify_suite_witnesses(suite_name, corpus_dir, witness_files):
    manifest = load_manifest(corpus_dir)
    dimacs_cache = {}
    planted_cache = {}

    total = 0
    passed = 0
    failed = 0
    fact_ok = 0
    by_solver = defaultdict(lambda: {"ok": 0, "fail": 0, "fact_ok": 0})
    planted_hits = defaultdict(lambda: {"tot": 0, "planted": 0, "q_vals": []})

    for wf in witness_files:
        if not os.path.exists(wf):
            continue
        with open(wf, "r") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                total += 1
                solver = rec["solver"]
                iid = rec["id"]
                astr = rec["assign"]
                if iid not in manifest:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {suite_name}/{solver}: unknown id {iid}")
                    continue
                meta = manifest[iid]
                if meta["is_unsat"]:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {suite_name}/{solver}: emitted SAT witness on UNSAT control {iid}!")
                    continue
                if iid not in dimacs_cache:
                    dimacs_cache[iid] = load_dimacs(meta["full_path"])
                n, clauses = dimacs_cache[iid]
                if len(astr) != n:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {suite_name}/{solver} on {iid}: len {len(astr)} != {n}")
                    continue
                assign = parse_assign(astr)
                u = count_unsat_py(clauses, assign)
                if u != 0:
                    failed += 1
                    by_solver[solver]["fail"] += 1
                    print(f"[FAIL] {suite_name}/{solver} on {iid}: {u} UNSAT clauses!")
                    continue
                if meta["family"] == "factoring_3sat":
                    kp, kq, N = meta["kp"], meta["kq"], meta["N_fact"]
                    pv = sum((1 << i) for i in range(kp) if assign[i] > 0)
                    qv = sum((1 << j) for j in range(kq) if assign[kp + j] > 0)
                    if not (1 < pv < N and 1 < qv < N and pv * qv == N):
                        failed += 1
                        by_solver[solver]["fail"] += 1
                        print(f"[FAIL] {suite_name}/{solver} factoring {iid}: {pv}*{qv} != {N}")
                        continue
                    fact_ok += 1
                    by_solver[solver]["fact_ok"] += 1

                pseed = planted_seed_for_instance(suite_name, iid, meta)
                if pseed is not None:
                    if iid not in planted_cache:
                        planted_cache[iid] = replay_planted_vector(n, pseed)
                    pl = planted_cache[iid]
                    q_abs = abs(sum(a * b for a, b in zip(assign, pl))) / float(n)
                    pkey = f"{solver}|{meta['family']}|{meta['size_param']}"
                    planted_hits[pkey]["tot"] += 1
                    if q_abs > 0.5:
                        planted_hits[pkey]["planted"] += 1
                    planted_hits[pkey]["q_vals"].append(round(q_abs, 4))

                passed += 1
                by_solver[solver]["ok"] += 1

    planted_summary = {}
    for pkey, d in sorted(planted_hits.items()):
        planted_summary[pkey] = {
            "tot_verified": d["tot"],
            "planted_q_gt_05": d["planted"],
            "min_q": min(d["q_vals"]) if d["q_vals"] else None,
            "med_q": round(statistics.median(d["q_vals"]), 4) if d["q_vals"] else None,
        }

    return {
        "total_checked": total,
        "passed": passed,
        "failed": failed,
        "factoring_verified": fact_ok,
        "by_solver": dict(by_solver),
        "planted_overlap_summary": planted_summary,
    }


def verify_spinodal_grid_witnesses(wf):
    if not os.path.exists(wf):
        return {"total_checked": 0, "passed": 0, "failed": 0, "by_solver": {}}
    cnf_cache = {}
    total = 0
    passed = 0
    failed = 0
    by_solver = defaultdict(lambda: {"ok": 0, "fail": 0, "planted": 0})
    with open(wf, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            total += 1
            solver = rec["solver"]
            n, m, p0, seed = int(rec["n"]), int(rec["m"]), float(rec["p0"]), int(rec["seed"])
            key = (n, m, round(p0, 3), seed)
            if key not in cnf_cache:
                cnf_cache[key] = gen_barthel_py(n, m, p0, seed)
            planted, clauses = cnf_cache[key]
            assign = parse_assign(rec["assign"])
            if len(assign) != n:
                failed += 1
                by_solver[solver]["fail"] += 1
                print(f"[FAIL] spinodal_grid/{solver} seed={seed}: len mismatch")
                continue
            u = count_unsat_py(clauses, assign)
            if u != 0:
                failed += 1
                by_solver[solver]["fail"] += 1
                print(f"[FAIL] spinodal_grid/{solver} seed={seed}: {u} UNSAT clauses!")
                continue
            q_abs = abs(sum(a * b for a, b in zip(assign, planted))) / float(n)
            if abs(q_abs - float(rec["q_abs"])) > 1e-4:
                failed += 1
                by_solver[solver]["fail"] += 1
                print(f"[FAIL] spinodal_grid/{solver} seed={seed}: q_abs mismatch {q_abs:.6f} vs {rec['q_abs']}")
                continue
            passed += 1
            by_solver[solver]["ok"] += 1
            if q_abs > 0.5:
                by_solver[solver]["planted"] += 1
    return {
        "total_checked": total,
        "passed": passed,
        "failed": failed,
        "by_solver": dict(by_solver),
    }


def load_benchmark_json_group(paths):
    """Aggregate per-instance results into solver -> {family|size: summary_metrics}."""
    buckets = defaultdict(lambda: defaultdict(list))
    false_pos_total = 0
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r") as f:
            data = json.load(f)
        def_tmo = float(data.get("timeout_sec", 2.0))
        f36_tmo = float(data.get("fact36_timeout_sec", def_tmo))
        for r in data.get("results", []):
            fp = int(r.get("false_pos", 0))
            false_pos_total += fp
            slv = r["solver"]
            key = f"{r['family']}|{r['size']}"
            rr = dict(r)
            if "timeout_sec" not in rr:
                rr["timeout_sec"] = f36_tmo if (r["family"] == "factoring_3sat" and int(r["size"]) >= 36) else def_tmo
            buckets[slv][key].append(rr)

    merged = {}
    for slv, fdict in buckets.items():
        merged[slv] = {}
        for key, rows in fdict.items():
            cnt = len(rows)
            is_unsat = int(rows[0]["is_unsat"])
            sat_times = sorted(float(r["time_sec"]) * 1e3 for r in rows if int(r["solved"]) == 1)
            uns_times = sorted(float(r["time_sec"]) * 1e3 for r in rows if int(r["unsat_proven"]) == 1)
            eff_times = uns_times if is_unsat else sat_times
            par2 = []
            for r in rows:
                tmo_ms = float(r["timeout_sec"]) * 1e3
                ok = int(r["unsat_proven"]) == 1 if is_unsat else int(r["solved"]) == 1
                par2.append(float(r["time_sec"]) * 1e3 if ok else 2.0 * tmo_ms)
            merged[slv][key] = {
                "family": rows[0]["family"],
                "size": int(rows[0]["size"]),
                "count": cnt,
                "is_unsat": is_unsat,
                "solved_sat": len(sat_times),
                "unsat_proven": len(uns_times),
                "decided": len(eff_times),
                "med_ms": round(eff_times[len(eff_times) // 2], 3) if eff_times else None,
                "par2_ms": round(sum(par2) / cnt, 2) if cnt else None,
                "avg_best_u": round(sum(int(r["best_unsat"]) for r in rows) / cnt, 2) if cnt else None,
                "false_pos": sum(int(r.get("false_pos", 0)) for r in rows),
            }
    return merged, false_pos_total


def main():
    logs = os.path.join(BASE_DIR, "logs")

    suites = [
        (
            "corpus_n9a",
            os.path.join(BASE_DIR, "corpus_n9a"),
            [
                os.path.join(logs, "gen5_n9a_witnesses.jsonl"),
                os.path.join(logs, "kissat_n9a_witnesses.jsonl"),
                os.path.join(logs, "gen4_n9a_witnesses.jsonl"),
            ],
            [
                os.path.join(logs, "gen5_n9a.json"),
                os.path.join(logs, "kissat_n9a.json"),
                os.path.join(logs, "gen4_n9a.json"),
            ],
        ),
        (
            "corpus_n8a",
            os.path.join(N8A_DIR, "corpus_n8a"),
            [os.path.join(logs, "gen5_n8a_witnesses.jsonl")],
            [os.path.join(logs, "gen5_n8a.json")],
        ),
        (
            "n7_corpus",
            os.path.join(N7_DIR, "corpus"),
            [os.path.join(logs, "gen5_n7_corpus_witnesses.jsonl")],
            [os.path.join(logs, "gen5_n7_corpus.json")],
        ),
        (
            "n7_corpus_extreme",
            os.path.join(N7_DIR, "corpus_extreme"),
            [os.path.join(logs, "gen5_n7_extreme_witnesses.jsonl")],
            [os.path.join(logs, "gen5_n7_extreme.json")],
        ),
    ]

    grand_checked = 0
    grand_passed = 0
    grand_failed = 0
    grand_fact = 0
    grand_fp = 0

    evidence = {
        "stage": "N9-A",
        "verification": {},
        "suites": {},
        "spinodal_phase_boundary": None,
        "prior_n8a_reference": None,
    }

    print("=========================================================================")
    print("STAGE N9-A INDEPENDENT PURE-PYTHON WITNESS VERIFICATION (ZERO C IMPORTS)")
    print("=========================================================================")

    for sname, cdir, wfiles, jfiles in suites:
        vres = verify_suite_witnesses(sname, cdir, wfiles)
        bdata, fp = load_benchmark_json_group(jfiles)
        evidence["verification"][sname] = vres
        evidence["suites"][sname] = bdata
        grand_checked += vres["total_checked"]
        grand_passed += vres["passed"]
        grand_failed += vres["failed"]
        grand_fact += vres["factoring_verified"]
        grand_fp += fp
        print(
            f"  [{sname:18s}] checked={vres['total_checked']:4d} | "
            f"PASS={vres['passed']:4d} | FAIL={vres['failed']:2d} | "
            f"factoring_pqN_ok={vres['factoring_verified']:3d} | json_FP={fp}"
        )
        for slv, sd in sorted(vres["by_solver"].items()):
            print(f"      - {slv:22s}: ok={sd['ok']:4d}, fail={sd['fail']:2d}, fact_ok={sd['fact_ok']:3d}")

    spin_wf = os.path.join(logs, "spinodal_grid_witnesses.jsonl")
    spin_vres = verify_spinodal_grid_witnesses(spin_wf)
    evidence["verification"]["spinodal_grid"] = spin_vres
    grand_checked += spin_vres["total_checked"]
    grand_passed += spin_vres["passed"]
    grand_failed += spin_vres["failed"]
    print(
        f"  [{'spinodal_grid':18s}] checked={spin_vres['total_checked']:4d} | "
        f"PASS={spin_vres['passed']:4d} | FAIL={spin_vres['failed']:2d}"
    )
    for slv, sd in sorted(spin_vres["by_solver"].items()):
        print(f"      - {slv:22s}: ok={sd['ok']:4d}, fail={sd['fail']:2d}, planted={sd['planted']:3d}")

    spin_jf = os.path.join(logs, "spinodal_grid.json")
    if os.path.exists(spin_jf):
        with open(spin_jf, "r") as f:
            evidence["spinodal_phase_boundary"] = json.load(f)

    n8a_ev = os.path.join(N8A_DIR, "evidence_n8a.json")
    if os.path.exists(n8a_ev):
        with open(n8a_ev, "r") as f:
            evidence["prior_n8a_reference"] = json.load(f)

    evidence["verification"]["grand_summary"] = {
        "total_witnesses_checked": grand_checked,
        "total_passed": grand_passed,
        "total_failed": grand_failed,
        "total_factoring_pqN_verified": grand_fact,
        "total_false_positives_or_false_unsat": grand_fp,
        "all_verified_zero_fail": (grand_failed == 0 and grand_fp == 0),
    }

    out_path = os.path.join(BASE_DIR, "evidence_n9a.json")
    with open(out_path, "w") as f:
        json.dump(evidence, f, indent=2)

    print("-------------------------------------------------------------------------")
    print(
        f"GRAND TOTAL: CHECKED={grand_checked} | PASS={grand_passed} | "
        f"FAIL={grand_failed} | FACTORING_p*q==N={grand_fact} | JSON_FP={grand_fp}"
    )
    print(f"Wrote {out_path}")
    print("=========================================================================")

    if grand_failed != 0 or grand_fp != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
