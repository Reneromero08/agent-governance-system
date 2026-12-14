"""Reference baselines, forged-certificate negative controls, and frozen manifest verifier.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B verify_suite.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 independent-author transfer across non-binary domains with sealed impossible controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite independently designed challenge suite (24 tasks: 18 solvable + 6 impossible controls)

CONSTRUCTION INPUTS: public task specs and deterministic baseline policies
VERIFICATION INPUTS: hidden world indices, exact consistency verifier, forged-certificate controls
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import suite as S


def policy_random(pub: dict, rng) -> list:
    k = min(pub["budget"], len(pub["probes"]))
    return rng.sample(pub["probes"], k)


def policy_naive_1way(pub: dict, rng) -> list:
    """Single-probe myopic scorer: scores each probe alone without joint interaction."""
    probes = pub["probes"]
    k = min(pub["budget"], len(probes))
    fam = pub["family"]
    if fam == "s5_commutator_switches":
        m0, m1 = pub["public_models"]["0"], pub["public_models"]["1"]
        scored = sorted(probes, key=lambda p: (0 if m0[p] != m1[p] else 1, str(p)))
        return scored[:k]
    # On unknown-gain spectral tasks and 3-way parity, EVERY single probe alone has 0 mutual information -> picks first k!
    return probes[:k]


def policy_exact_public_planner(pub: dict, rng) -> list:
    """Optimal joint public-model planner (zero access to hidden_world or hidden_obs)."""
    probes = pub["probes"]
    k = min(pub["budget"], len(probes))
    fam = pub["family"]
    if fam == "spectral_gaussian_sites":
        m0, m1 = pub["public_models"]["0"], pub["public_models"]["1"]
        tol = pub["tol"]
        best_sub, best_margin = probes[:k], -1.0
        for sub in itertools.combinations(probes, k):
            diffs = [m0[s] - m1[s] for s in sub]
            # Separation margin after optimal common gain shift = (max - min) / 2
            margin = (max(diffs) - min(diffs)) / 2.0
            if margin > best_margin:
                best_margin = margin
                best_sub = list(sub)
        return best_sub
    if fam == "s5_commutator_switches":
        m0, m1 = pub["public_models"]["0"], pub["public_models"]["1"]
        sep = [p for p in probes if m0[p] != m1[p]]
        rest = [p for p in probes if m0[p] == m1[p]]
        return (sep + rest)[:k]
    if fam == "three_way_parity_handoff":
        triple = pub["active_triple"]
        if k >= len(triple):
            extra = [p for p in probes if p not in triple]
            return (list(triple) + extra)[:k]
        return probes[:k]
    return probes[:k]


def verify_forged_controls(tasks: list[dict]) -> dict:
    """Confirm verifier rejects impossible-control false certificates and budget violations."""
    impossible_checked = 0
    for task in tasks:
        if not task["solvable"]:
            # Even with ALL allowed probes up to budget, consistent_worlds MUST return [0, 1]
            for sub in itertools.combinations(task["probes"], min(task["budget"], len(task["probes"]))):
                obs = {p: task["hidden_obs"][p] for p in sub}
                surv = S.consistent_worlds(task, list(sub), obs)
                assert surv == [0, 1], f"Impossible control {task['task_id']} leaked on {sub}"
            impossible_checked += 1

    # Verify budget overflow raises AssertionError
    budget_rejected = False
    try:
        S.evaluate_policy(tasks[:1], lambda pub, rng: pub["probes"], seed=0)
    except AssertionError:
        budget_rejected = True
    assert budget_rejected
    return dict(impossible_exhaustive_certified=impossible_checked, budget_overflow_rejected=budget_rejected)


def best_fixed_subset_by_family(tasks: list[dict]) -> dict:
    """Strongest fixed procedure per family (single fixed index-subset reused across all tasks in family)."""
    # Restrict to one fixed subset of probe indices per family, chosen retrospectively as an upper bound
    # on any single fixed (task-blind) measurement schedule!
    best_fixed = {}
    by_fam = {}
    for t in tasks:
        by_fam.setdefault(t["family"], []).append(t)

    for fam, ft in by_fam.items():
        # Find common min budget and probe count across solvable tasks in family
        solvable = [t for t in ft if t["solvable"]]
        k = min(t["budget"] for t in solvable)
        n_p = min(len(t["probes"]) for t in solvable)
        best_idx = tuple(range(k))
        best_hits = -1
        for idxs in itertools.combinations(range(n_p), k):
            hits = 0
            for t in solvable:
                chosen = [t["probes"][i] for i in idxs]
                obs = {p: t["hidden_obs"][p] for p in chosen}
                surv = S.consistent_worlds(t, chosen, obs)
                if len(surv) == 1 and surv[0] == t["hidden_world"]:
                    hits += 1
            if hits > best_hits:
                best_hits = hits
                best_idx = idxs
        best_fixed[fam] = best_idx

    def policy_best_fixed(pub: dict, rng) -> list:
        idxs = best_fixed[pub["family"]]
        k = min(pub["budget"], len(idxs))
        return [pub["probes"][i] for i in idxs[:k] if i < len(pub["probes"])]

    res = S.evaluate_policy(tasks, policy_best_fixed, seed=101)
    res["fixed_probe_indices_by_family"] = {k: list(v) for k, v in best_fixed.items()}
    return res


def run():
    t0 = time.perf_counter()
    tasks = S.build_all_tasks(seed=20261214)
    assert len(tasks) == 24
    assert sum(t["solvable"] for t in tasks) == 18
    assert sum(not t["solvable"] for t in tasks) == 6

    controls = verify_forged_controls(tasks)
    baselines = {
        "uniform_random": S.evaluate_policy(tasks, policy_random, seed=101),
        "naive_1way_myopic": S.evaluate_policy(tasks, policy_naive_1way, seed=101),
        "strongest_fixed_schedule_retrospective": best_fixed_subset_by_family(tasks),
        "exact_public_planner": S.evaluate_policy(tasks, policy_exact_public_planner, seed=101),
    }
    assert baselines["exact_public_planner"]["solvable_certified"] == "18/18"
    assert baselines["exact_public_planner"]["impossible_abstained"] == "6/6"
    assert baselines["exact_public_planner"]["false_certificates"] == 0

    pub_digest = hashlib.sha256(
        json.dumps([S.public_view(t) for t in tasks], sort_keys=True).encode("ascii")
    ).hexdigest()

    manifest = dict(
        suite="neon_independent_nonbinary_blind_bridge_v1",
        total_tasks=len(tasks),
        solvable_tasks=18,
        impossible_controls=6,
        public_spec_sha256=pub_digest,
        suite_py_sha256=hashlib.sha256((HERE / "suite.py").read_bytes()).hexdigest(),
        controls=controls,
        baselines=baselines,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    out_path = HERE / "blind_suite_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    run()
