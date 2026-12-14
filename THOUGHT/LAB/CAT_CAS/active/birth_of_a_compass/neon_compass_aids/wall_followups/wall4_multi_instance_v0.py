"""Multi-instance pinned-v0 Wall 4 ablation (follow-up to COMPASS-20261214032845).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B wall4_multi_instance_v0.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 multi-instance pinned Lanczos v0 ablation for Wall 4 three-body step
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched component timing and solve-rate comparison on independent n=500 instances

Imports the pinned Wall 4 benchmark (SHA-256 3193321f6da7589e6f15a51bd6304b605ede2d3188656e644f83f8b80f2d8fdd)
without modifying it, generates 12 independent n=500, m=2907, p_0=0.240 instances (seeds 10001..10012,
disjoint from seed 9840), pins 4 deterministic Lanczos starting vectors v0 per instance (48 matched pairs),
and compares all four arms:
  (0, 0)      spectral seed alone
  (40, 0)     spectral + 3-body torus alone
  (0, 2000)   spectral + local search (NO 3-body torus)
  (40, 2000)  spectral + 3-body torus + local search
Records exact clause verification, component wall-clock timings, paired McNemar concordance,
and SHA-256 catalytic XOR tape restoration.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

CAT_CAS = Path(__file__).resolve().parents[4]
PEER_PATH = CAT_CAS / "active" / "c_wall_4_weak_eth" / "kikuchi_torus_vs_z3_benchmark.py"
EXPECTED_PIN = "3193321f6da7589e6f15a51bd6304b605ede2d3188656e644f83f8b80f2d8fdd"


def load_pinned_peer():
    raw = PEER_PATH.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    assert actual == EXPECTED_PIN, f"Pin mismatch: {actual} != {EXPECTED_PIN}"
    spec = importlib.util.spec_from_file_location("wall4_peer_pinned", PEER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def verify_clauses(clauses, assignment: list[int]) -> int:
    return sum(
        1
        for (v0, v1, v2), (s0, s1, s2) in clauses
        if not (s0 * assignment[v0] > 0 or s1 * assignment[v1] > 0 or s2 * assignment[v2] > 0)
    )


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    t_all = time.perf_counter()
    peer = load_pinned_peer()
    original_eigsh = peer.eigsh

    n = 500
    m = 2907
    p0 = 0.240
    instance_seeds = list(range(10001, 10013))  # 12 independent instances (disjoint from 9840)
    v0_seeds = [0, 1, 2, 3]  # 4 pinned starts per instance -> 48 matched pairs
    arms = [(0, 0), (40, 0), (0, 2000), (40, 2000)]

    records = []
    solved_counts = {str(a): 0 for a in arms}
    arm_times_ms = {str(a): [] for a in arms}
    lanczos_times_ms = []
    torus_only_wins = 0
    local_only_wins = 0
    both_solve = 0
    neither_solves = 0
    restore_pass = 0
    restore_total = 0

    for inst_seed in instance_seeds:
        clauses, _ = peer.gen_barthel_3sat(n, m, p0, inst_seed)
        inst_solved = {str(a): 0 for a in arms}
        for v_seed in v0_seeds:
            rng_seed = inst_seed * 100 + v_seed

            def pinned_eigsh(A, **kw):
                v0 = np.random.default_rng(rng_seed).normal(size=A.shape[0])
                return original_eigsh(A, **kw, v0=v0)

            peer.eigsh = pinned_eigsh
            t_l0 = time.perf_counter()
            soft, before_unsat, _ = peer.lanczos_mf_kikuchi_k2_seed(n, clauses)
            l_ms = (time.perf_counter() - t_l0) * 1000.0
            lanczos_times_ms.append(l_ms)

            arm_out = {}
            for steps, flips in arms:
                t_a0 = time.perf_counter()
                x, claimed_unsat, _ = peer.torus_and_greedy_refine(n, clauses, soft.copy(), steps, flips)
                a_ms = (time.perf_counter() - t_a0) * 1000.0
                asgn = [int(v) for v in x]
                assert len(asgn) == n and set(asgn) <= {-1, 1}
                bad = verify_clauses(clauses, asgn)
                assert bad == claimed_unsat, f"Clause count mismatch: {bad} != {claimed_unsat}"
                key = str((steps, flips))
                arm_times_ms[key].append(a_ms)
                if bad == 0:
                    solved_counts[key] += 1
                    inst_solved[key] += 1
                    ok_r, _ = peer.catalytic_xor_verify_and_restore(n, x, seed=rng_seed)
                    restore_total += 1
                    if ok_r:
                        restore_pass += 1
                arm_out[key] = {"unsat": bad, "refine_ms": round(a_ms, 2)}

            assert arm_out["(0, 0)"]["unsat"] == before_unsat
            s_local = arm_out["(0, 2000)"]["unsat"] == 0
            s_torus = arm_out["(40, 2000)"]["unsat"] == 0
            if s_local and s_torus:
                both_solve += 1
            elif s_torus and not s_local:
                torus_only_wins += 1
            elif s_local and not s_torus:
                local_only_wins += 1
            else:
                neither_solves += 1

            records.append({
                "instance_seed": inst_seed,
                "v0_seed": v_seed,
                "lanczos_ms": round(l_ms, 2),
                "arms": arm_out,
            })

        print(
            f"[Wall4] inst={inst_seed} solved: (0,0)={inst_solved['(0, 0)']}/4 "
            f"(40,0)={inst_solved['(40, 0)']}/4 (0,2000)={inst_solved['(0, 2000)']}/4 "
            f"(40,2000)={inst_solved['(40, 2000)']}/4",
            flush=True,
        )

    total_pairs = len(records)
    mcnemar_p = exact_mcnemar_two_sided(torus_only_wins, local_only_wins)
    # Count instances where at least 1 of 4 starts solved per arm
    inst_any_solved = {}
    for arm_k in [str(a) for a in arms]:
        inst_any_solved[arm_k] = sum(
            1
            for s in instance_seeds
            if any(r["arms"][arm_k]["unsat"] == 0 for r in records if r["instance_seed"] == s)
        )

    summary = {
        "benchmark": "wall4_multi_instance_pinned_v0_ablation",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "peer_sha256": EXPECTED_PIN,
        "n": n,
        "m": m,
        "p0": p0,
        "n_instances": len(instance_seeds),
        "n_v0_per_instance": len(v0_seeds),
        "total_matched_pairs": total_pairs,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "solved_pairs_by_arm": solved_counts,
        "solved_rate_pct_by_arm": {
            k: round(v / total_pairs * 100.0, 2) for k, v in solved_counts.items()
        },
        "instances_with_any_solve_of_12": inst_any_solved,
        "paired_concordance_torus_vs_local": {
            "both_solve": both_solve,
            "torus_plus_local_only": torus_only_wins,
            "local_only": local_only_wins,
            "neither_solves": neither_solves,
            "mcnemar_two_sided_p": round(mcnemar_p, 6),
        },
        "timing_ms": {
            "lanczos_mean_ms": round(statistics.mean(lanczos_times_ms), 2),
            "lanczos_median_ms": round(statistics.median(lanczos_times_ms), 2),
            "refine_mean_ms_by_arm": {
                k: round(statistics.mean(vs), 2) for k, vs in arm_times_ms.items()
            },
            "refine_median_ms_by_arm": {
                k: round(statistics.median(vs), 2) for k, vs in arm_times_ms.items()
            },
            "mean_total_ms_local_arm": round(
                statistics.mean(lanczos_times_ms) + statistics.mean(arm_times_ms["(0, 2000)"]), 2
            ),
            "mean_total_ms_torus_plus_local_arm": round(
                statistics.mean(lanczos_times_ms) + statistics.mean(arm_times_ms["(40, 2000)"]), 2
            ),
        },
        "catalytic_xor_restorations": f"{restore_pass}/{restore_total}",
        "records": records,
    }
    out_path = Path(__file__).with_name("wall4_v0_results.json")
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Wall4 DONE] pairs={total_pairs} solved={solved_counts} "
        f"concordance=(both={both_solve}, torus_only={torus_only_wins}, local_only={local_only_wins}, "
        f"neither={neither_solves}, p={mcnemar_p:.4f}) restore={restore_pass}/{restore_total} ({summary['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
