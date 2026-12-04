#!/usr/bin/env python3
"""
verify_t0.py

Pure-Python independent zero-cheat verifier for Stage N10 Track T0:
  1. Verifies SHA-256 of every CNF on disk against manifest_satcomp50.json.
  2. Parses every SAT witness (`v ... 0` lines) emitted by BOTH Kissat 4.0.4 and GEN5_UNIFIED
     directly from raw solver stdout logs and evaluates EVERY clause of the raw DIMACS CNF
     in pure Python (0 unsatisfied clauses required; detects partial/conflicting/invalid models!).
  3. Checks 0 SAT/UNSAT disagreements between GEN5_UNIFIED and Kissat 4.0.4
     (and cross-checks against GBD recorded ground-truth status where known!).
  4. Computes exact scoreboard, PAR-2, family breakdown, size/failure-mode breakdown,
     and applies Opus 5.5's exact binary kill rule:
       GEN5_solved < 0.50 * Kissat_solved  =>  ARCHIVE GEN5 / RETIRE "BEATS KISSAT" CLAIM
  5. Writes evidence_t0_calibration.json with complete machine-readable receipts.
"""

import collections
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "manifest_satcomp50.json"
RAW_RESULTS_PATH = BASE_DIR / "logs" / "t0_raw_results.json"
EVIDENCE_PATH = BASE_DIR / "evidence_t0_calibration.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_dimacs_model(stdout_path: Path):
    """Parse standard DIMACS `v ...` lines into a dict var(int>0) -> bool."""
    assign = {}
    saw_zero = False
    conflict = False
    with open(stdout_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("v ") and line.strip() != "v":
                continue
            for tok in line[1:].split():
                val = int(tok)
                if val == 0:
                    saw_zero = True
                    break
                var = abs(val)
                sign = val > 0
                if var in assign and assign[var] != sign:
                    conflict = True
                assign[var] = sign
    return assign, saw_zero, conflict


def verify_cnf_witness_pure_python(cnf_path: Path, assign: dict):
    """Stream raw DIMACS CNF in pure Python and check every single clause."""
    n_clauses = 0
    unsat_clauses = 0
    cur_sat = False
    cur_len = 0
    max_var_seen = 0

    with open(cnf_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.lstrip()
            if not s or s[0] == "c" or s[0] == "p":
                continue
            if s[0] == "%":
                break
            for tok in s.split():
                if tok == "%":
                    break
                lit = int(tok)
                if lit == 0:
                    n_clauses += 1
                    if not cur_sat:
                        unsat_clauses += 1
                    cur_sat = False
                    cur_len = 0
                else:
                    cur_len += 1
                    v = abs(lit)
                    if v > max_var_seen:
                        max_var_seen = v
                    if not cur_sat:
                        val = assign.get(v)
                        if val is not None and ((lit > 0 and val) or (lit < 0 and not val)):
                            cur_sat = True
    if cur_len > 0:
        n_clauses += 1
        if not cur_sat:
            unsat_clauses += 1

    return n_clauses, unsat_clauses, max_var_seen


def get_kissat_version(bin_path: str) -> str:
    try:
        out = subprocess.check_output([bin_path, "--version"], text=True, timeout=5).strip()
        return out
    except Exception:
        return "unknown"


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(RAW_RESULTS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    timeout_sec = float(raw["timeout_sec"])
    instances = {e["id"]: e for e in manifest["instances"]}
    ordered_ids = [e["id"] for e in manifest["instances"][: raw["n_instances"]]]

    # 1. Verify CNF SHA-256 integrity on disk
    sha_ok = 0
    sha_fail = 0
    for inst_id in ordered_ids:
        e = instances[inst_id]
        actual = sha256_file(BASE_DIR / e["local_cnf"])
        if actual == e["cnf_sha256"]:
            sha_ok += 1
        else:
            sha_fail += 1
            print(f"[FAIL SHA256] {inst_id}: expected={e['cnf_sha256']} actual={actual}", flush=True)

    # Index runs by (id, solver)
    runs = {(r["id"], r["solver"]): dict(r) for r in raw["runs"]}

    # 2. Pure-Python SAT witness verification for BOTH solvers
    witness_checks = {"kissat": {"sat_claims": 0, "verified": 0, "failed": 0},
                      "gen5": {"sat_claims": 0, "verified": 0, "failed": 0}}
    witness_failures = []

    for inst_id in ordered_ids:
        cnf_path = BASE_DIR / instances[inst_id]["local_cnf"]
        for solver in ("kissat", "gen5"):
            r = runs[(inst_id, solver)]
            if r["outcome"] == "SAT":
                witness_checks[solver]["sat_claims"] += 1
                stdout_path = BASE_DIR / r["stdout_file"]
                assign, saw_zero, conflict = parse_dimacs_model(stdout_path)
                n_cl, unsat_cl, max_v = verify_cnf_witness_pure_python(cnf_path, assign)
                ok = (not conflict) and (unsat_cl == 0) and (n_cl > 0) and (len(assign) > 0)
                r["witness_verified"] = ok
                r["witness_clauses_checked"] = n_cl
                r["witness_unsat_clauses"] = unsat_cl
                r["witness_vars_assigned"] = len(assign)
                r["witness_saw_zero"] = saw_zero
                r["witness_conflict"] = conflict
                if ok:
                    witness_checks[solver]["verified"] += 1
                else:
                    witness_checks[solver]["failed"] += 1
                    witness_failures.append({
                        "id": inst_id, "solver": solver, "unsat_cl": unsat_cl,
                        "n_cl": n_cl, "conflict": conflict, "n_assigned": len(assign),
                    })
                    # Unsound SAT claim must NEVER count as solved!
                    r["solved"] = False
                    r["outcome"] = "INVALID_SAT"
                    r["par2_sec"] = 2.0 * timeout_sec
            else:
                r["witness_verified"] = None

    # 3. Check SAT/UNSAT disagreements between solvers and against GBD recorded ground truth
    solver_disagreements = []
    gbd_disagreements = []
    for inst_id in ordered_ids:
        rk = runs[(inst_id, "kissat")]
        rg = runs[(inst_id, "gen5")]
        if rk["outcome"] in ("SAT", "UNSAT") and rg["outcome"] in ("SAT", "UNSAT"):
            if rk["outcome"] != rg["outcome"]:
                solver_disagreements.append({
                    "id": inst_id, "kissat": rk["outcome"], "gen5": rg["outcome"],
                    "gbd": instances[inst_id].get("gbd_recorded_result"),
                })
        gbd_res = (instances[inst_id].get("gbd_recorded_result") or "").lower()
        for solver, r in (("kissat", rk), ("gen5", rg)):
            if gbd_res in ("sat", "unsat") and r["outcome"] in ("SAT", "UNSAT"):
                if r["outcome"].lower() != gbd_res:
                    gbd_disagreements.append({
                        "id": inst_id, "solver": solver, "solver_outcome": r["outcome"], "gbd": gbd_res,
                    })

    # 4. Aggregate metrics & Opus 5.5 kill decision
    def summarize_solver(solver_name: str):
        sruns = [runs[(i, solver_name)] for i in ordered_ids]
        sat_n = sum(1 for r in sruns if r["outcome"] == "SAT")
        unsat_n = sum(1 for r in sruns if r["outcome"] == "UNSAT")
        solved_n = sat_n + unsat_n
        tmo_n = sum(1 for r in sruns if r["outcome"] == "TIMEOUT")
        crash_n = sum(1 for r in sruns if r["outcome"] == "CRASH")
        inv_n = sum(1 for r in sruns if r["outcome"] == "INVALID_SAT")
        par2_mean = sum(r["par2_sec"] for r in sruns) / len(sruns)
        par2_total = sum(r["par2_sec"] for r in sruns)
        solved_times = sorted(r["wall_sec"] for r in sruns if r["solved"])
        med_solved_sec = statistics.median(solved_times) if solved_times else None
        max_rss_mb = max(r["max_rss_kb"] for r in sruns) / 1024.0
        med_rss_mb = statistics.median(r["max_rss_kb"] for r in sruns) / 1024.0
        fail_modes = collections.Counter(r["failure_mode"] for r in sruns if r["failure_mode"])
        return {
            "total": len(sruns),
            "solved": solved_n,
            "sat": sat_n,
            "unsat": unsat_n,
            "timeout": tmo_n,
            "crash": crash_n,
            "invalid_sat": inv_n,
            "par2_mean_sec": round(par2_mean, 3),
            "par2_total_sec": round(par2_total, 3),
            "median_solved_sec": round(med_solved_sec, 4) if med_solved_sec is not None else None,
            "max_rss_mb": round(max_rss_mb, 2),
            "median_rss_mb": round(med_rss_mb, 2),
            "failure_modes": dict(fail_modes),
        }

    ksum = summarize_solver("kissat")
    gsum = summarize_solver("gen5")

    both_solved = sum(1 for i in ordered_ids if runs[(i, "kissat")]["solved"] and runs[(i, "gen5")]["solved"])
    kissat_only = sum(1 for i in ordered_ids if runs[(i, "kissat")]["solved"] and not runs[(i, "gen5")]["solved"])
    gen5_only = sum(1 for i in ordered_ids if not runs[(i, "kissat")]["solved"] and runs[(i, "gen5")]["solved"])
    neither_solved = sum(1 for i in ordered_ids if not runs[(i, "kissat")]["solved"] and not runs[(i, "gen5")]["solved"])

    # Speedups on commonly solved instances
    common_ratios = []
    for i in ordered_ids:
        rk, rg = runs[(i, "kissat")], runs[(i, "gen5")]
        if rk["solved"] and rg["solved"]:
            common_ratios.append(rg["wall_sec"] / max(rk["wall_sec"], 1e-4))
    geo_slowdown_on_common = (
        math.exp(sum(math.log(x) for x in common_ratios) / len(common_ratios))
        if common_ratios else None
    )

    ratio = (gsum["solved"] / ksum["solved"]) if ksum["solved"] > 0 else float("inf")
    if gsum["solved"] < 0.50 * ksum["solved"]:
        verdict = "ARCHIVE GEN5 / RETIRE \"BEATS KISSAT\" CLAIM"
        verdict_code = "ARCHIVE"
    else:
        verdict = "KEEP GEN5 (PASSED >= 50% OF KISSAT THRESHOLD)"
        verdict_code = "KEEP"

    # Family breakdown
    by_family = collections.defaultdict(lambda: {"n": 0, "kissat_solved": 0, "gen5_solved": 0,
                                                 "gen5_crash": 0, "gen5_timeout": 0,
                                                 "kissat_par2": 0.0, "gen5_par2": 0.0})
    for i in ordered_ids:
        fam = instances[i]["family"]
        rk, rg = runs[(i, "kissat")], runs[(i, "gen5")]
        bf = by_family[fam]
        bf["n"] += 1
        if rk["solved"]: bf["kissat_solved"] += 1
        if rg["solved"]: bf["gen5_solved"] += 1
        if rg["outcome"] == "CRASH": bf["gen5_crash"] += 1
        if rg["outcome"] == "TIMEOUT": bf["gen5_timeout"] += 1
        bf["kissat_par2"] += rk["par2_sec"]
        bf["gen5_par2"] += rg["par2_sec"]
    family_summary = {}
    for fam, d in sorted(by_family.items(), key=lambda kv: (-kv[1]["n"], kv[0])):
        d["kissat_par2_mean"] = round(d["kissat_par2"] / d["n"], 2)
        d["gen5_par2_mean"] = round(d["gen5_par2"] / d["n"], 2)
        del d["kissat_par2"]
        del d["gen5_par2"]
        family_summary[fam] = d

    # Size-bucket breakdown (by variable count)
    def size_bucket(v: int) -> str:
        if v <= 1_000: return "small (n <= 1,000)"
        if v <= 10_000: return "medium (1,001 <= n <= 10,000)"
        if v <= 50_000: return "large (10,001 <= n <= 50,000)"
        return "very_large (n > 50,000)"

    bucket_order = [
        "small (n <= 1,000)",
        "medium (1,001 <= n <= 10,000)",
        "large (10,001 <= n <= 50,000)",
        "very_large (n > 50,000)",
    ]
    by_size = {b: {"n": 0, "kissat_solved": 0, "gen5_solved": 0, "gen5_crash": 0,
                   "gen5_timeout": 0, "kissat_max_rss_mb": 0.0, "gen5_max_rss_mb": 0.0}
               for b in bucket_order}
    for i in ordered_ids:
        b = size_bucket(instances[i]["gbd_vars"])
        rk, rg = runs[(i, "kissat")], runs[(i, "gen5")]
        bs = by_size[b]
        bs["n"] += 1
        if rk["solved"]: bs["kissat_solved"] += 1
        if rg["solved"]: bs["gen5_solved"] += 1
        if rg["outcome"] == "CRASH": bs["gen5_crash"] += 1
        if rg["outcome"] == "TIMEOUT": bs["gen5_timeout"] += 1
        bs["kissat_max_rss_mb"] = round(max(bs["kissat_max_rss_mb"], rk["max_rss_kb"] / 1024.0), 2)
        bs["gen5_max_rss_mb"] = round(max(bs["gen5_max_rss_mb"], rg["max_rss_kb"] / 1024.0), 2)

    # GEN5 routing path breakdown
    gen5_routing = collections.Counter()
    for i in ordered_ids:
        rg = runs[(i, "gen5")]
        dm = rg.get("diag_meta", {})
        is_st = dm.get("is_structured")
        xr = float(dm.get("xor_ratio", 0.0)) if "xor_ratio" in dm else 0.0
        br = float(dm.get("bin_ratio", 0.0)) if "bin_ratio" in dm else 0.0
        n_v = int(dm.get("n", 0)) if "n" in dm else 0
        if is_st is None:
            gen5_routing["parse_or_early_fail"] += 1
        elif is_st == "0":
            gen5_routing["physics_kikuchi_bp_probsat"] += 1
        elif xr >= 0.25 and br < 0.05 and n_v > 180:
            gen5_routing["xor_hybrid_cavity_mrb_cdcl"] += 1
        else:
            gen5_routing["structured_stage0a_cdcl"] += 1

    per_instance = []
    for i in ordered_ids:
        e = instances[i]
        rk, rg = runs[(i, "kissat")], runs[(i, "gen5")]
        per_instance.append({
            "index": e["index"],
            "id": i,
            "gbd_hash": e["gbd_hash"],
            "family": e["family"],
            "original_filename": e["original_filename"],
            "vars": e["gbd_vars"],
            "clauses": e["gbd_clauses"],
            "cnf_bytes": e["cnf_bytes"],
            "cnf_sha256": e["cnf_sha256"],
            "gbd_recorded_result": e.get("gbd_recorded_result"),
            "kissat": {
                "outcome": rk["outcome"], "wall_sec": rk["wall_sec"], "par2_sec": rk["par2_sec"],
                "max_rss_mb": round(rk["max_rss_kb"] / 1024.0, 2),
                "witness_verified": rk["witness_verified"], "failure_mode": rk["failure_mode"],
            },
            "gen5": {
                "outcome": rg["outcome"], "wall_sec": rg["wall_sec"], "par2_sec": rg["par2_sec"],
                "max_rss_mb": round(rg["max_rss_kb"] / 1024.0, 2),
                "witness_verified": rg["witness_verified"], "failure_mode": rg["failure_mode"],
                "diag_meta": rg["diag_meta"],
            },
        })

    evidence = {
        "stage": "N10-T0",
        "title": "Brutal Reality Calibration: Unmodified GEN5_UNIFIED vs Kissat 4.0.4 on 50 SAT Competition 2024 Main Track Instances",
        "protocol": {
            "benchmark_suite": manifest["benchmark_suite"],
            "selection_protocol": manifest["selection_protocol"],
            "timeout_sec": timeout_sec,
            "threads_per_solver": 1,
            "max_concurrent_workers": raw["workers"],
            "mem_limit_gib_per_worker": raw["mem_limit_bytes"] / (1024**3),
            "kissat_version": get_kissat_version(raw["kissat_bin"]),
            "gen5_source": "../n9a_gen5_sat_frontier/gen5_solver.c (unmodified GEN5_UNIFIED via gen5_cli.c)",
        },
        "integrity_and_verification": {
            "cnf_sha256_verified": sha_ok,
            "cnf_sha256_failed": sha_fail,
            "witness_checks": witness_checks,
            "witness_failures": witness_failures,
            "solver_sat_unsat_disagreements": len(solver_disagreements),
            "solver_disagreement_details": solver_disagreements,
            "gbd_ground_truth_disagreements": len(gbd_disagreements),
            "gbd_disagreement_details": gbd_disagreements,
            "all_checks_clean": (
                sha_fail == 0
                and witness_checks["kissat"]["failed"] == 0
                and witness_checks["gen5"]["failed"] == 0
                and len(solver_disagreements) == 0
                and len(gbd_disagreements) == 0
            ),
        },
        "scoreboard": {
            "kissat_4_0_4": ksum,
            "gen5_unified": gsum,
            "gen5_over_kissat_solved_ratio": round(ratio, 4) if math.isfinite(ratio) else None,
            "opus55_threshold_ratio": 0.50,
            "verdict_code": verdict_code,
            "verdict": verdict,
            "head_to_head_overlap": {
                "both_solved": both_solved,
                "kissat_only": kissat_only,
                "gen5_only": gen5_only,
                "neither_solved": neither_solved,
                "gen5_geom_mean_slowdown_on_common": round(geo_slowdown_on_common, 3) if geo_slowdown_on_common else None,
            },
        },
        "gen5_routing_breakdown": dict(gen5_routing),
        "by_size_bucket": by_size,
        "by_family": family_summary,
        "per_instance": per_instance,
    }

    with open(EVIDENCE_PATH, "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    print("=" * 96)
    print("STAGE N10 TRACK T0 -- INDEPENDENT PURE-PYTHON VERIFICATION RECEIPT")
    print("=" * 96)
    print(f"CNF SHA-256 Integrity : {sha_ok}/{len(ordered_ids)} PASS (FAIL={sha_fail})")
    print(f"Kissat 4.0.4 Witnesses: {witness_checks['kissat']['verified']}/{witness_checks['kissat']['sat_claims']} VERIFIED (FAIL={witness_checks['kissat']['failed']})")
    print(f"GEN5_UNIFIED Witnesses: {witness_checks['gen5']['verified']}/{witness_checks['gen5']['sat_claims']} VERIFIED (FAIL={witness_checks['gen5']['failed']})")
    print(f"SAT/UNSAT Disagreements (GEN5 vs Kissat): {len(solver_disagreements)}")
    print(f"SAT/UNSAT Disagreements (vs GBD truth)  : {len(gbd_disagreements)}")
    print("-" * 96)
    print(f"Kissat 4.0.4 : Solved {ksum['solved']:2d}/{ksum['total']} (SAT={ksum['sat']:2d}, UNSAT={ksum['unsat']:2d}, TMO={ksum['timeout']:2d}, CRASH={ksum['crash']:2d}) | PAR-2={ksum['par2_mean_sec']:.2f}s | MedSolved={ksum['median_solved_sec']}s")
    print(f"GEN5_UNIFIED : Solved {gsum['solved']:2d}/{gsum['total']} (SAT={gsum['sat']:2d}, UNSAT={gsum['unsat']:2d}, TMO={gsum['timeout']:2d}, CRASH={gsum['crash']:2d}) | PAR-2={gsum['par2_mean_sec']:.2f}s | MedSolved={gsum['median_solved_sec']}s")
    print(f"Overlap      : Both={both_solved}, Kissat-only={kissat_only}, GEN5-only={gen5_only}, Neither={neither_solved}")
    if geo_slowdown_on_common is not None:
        print(f"Common-Solved Speed: GEN5 geometric-mean slowdown vs Kissat = {geo_slowdown_on_common:.2f}x")
    print(f"Ratio        : GEN5 / Kissat = {gsum['solved']} / {ksum['solved']} = {ratio:.4f} ({ratio*100:.1f}%) vs 50.0% kill threshold")
    print(f"VERDICT      : {verdict}")
    print("=" * 96)

    if not evidence["integrity_and_verification"]["all_checks_clean"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
