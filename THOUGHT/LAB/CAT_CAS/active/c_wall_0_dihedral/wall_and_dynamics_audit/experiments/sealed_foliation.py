"""Qwen B2: sealed, pre-registered foliation re-run.

FRAME: calibration

The claim under audit:
    "multiplier N=35: 152 vars, 9,023 steps solved"

It came from a 100-draw random search over foliation parameters, scored on
whether the draw factors N. That is selection-on-the-answer. V21's own result
files record 1/100 solving at N=35 and 15/100 at N=21.

This harness removes selection by construction:

  1  draw K foliation parameter tuples once, from a fixed seed that does not
     depend on N, using the same grid as V21
  2  hold them fixed and apply every tuple to every N
  3  report the full solve matrix, plus the step distribution per N

No parameter is ever chosen because it worked. The reported statistic is
P(solve | fixed foliation), which is comparable across N.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/sealed_foliation.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
REPO = _repo_root()
V21 = REPO / "THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator/v21_multifoliation"
sys.path.insert(0, str(V21))
sys.path.insert(
    0,
    str(REPO / "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus"
        "/14_noncollapse_frontier"),
)
sys.path.insert(
    0,
    str(REPO / "THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator"
        "/v19_factoring_sat"),
)

from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)
import exp_v19_factoring_sat as v19  # noqa: E402
from exp_v21_multifoliation_35 import run_foliation  # noqa: E402

SEED = 20261129
K = 60
MAX_STEPS = 10_000
NS = (21, 35, 55, 77)


def draw_foliations(k, seed):
    """Draw k tuples from V21's grid. Seed depends on nothing but the seed."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        out.append(dict(
            params=SelfOrganizingFlowParameters(
                alpha=float(rng.choice([2.5, 5.0, 10.0])),
                beta=float(rng.choice([10.0, 20.0, 40.0])),
                gamma=float(rng.choice([0.25, 0.35, 0.49])),
                delta=float(rng.choice([0.02, 0.05, 0.1])),
                zeta=float(rng.choice([0.0, 0.1, 0.2])),
                long_memory_cap_factor=float(rng.choice([1.0e2, 1.0e4, 1.0e6])),
            ),
            h=float(rng.choice([5.0e-4, 1.0e-3, 2.0e-3, 5.0e-3])),
            selector_rate=float(rng.choice([10.0, 20.0, 40.0])),
            boundary_release_rate=float(rng.choice([5.0, 10.0, 20.0])),
            truth_gain=float(rng.choice([2.0, 4.0, 8.0])),
            perturbation=float(rng.choice([0.005, 0.01, 0.02])),
            mode=str(rng.choice(["exact_product", "selector_min"])),
        ))
    return out


def wilson_interval(successes, trials, z=1.959963985):
    """95% Wilson score interval for a binomial proportion.

    Reported because a raw 0/60 is not "zero percent": with 60 draws the upper
    bound is about 5%, which is consistent with the 1% rate V21 reported.
    """
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = (z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
            / denom)
    return (max(0.0, centre - half), min(1.0, centre + half))


def transfer_power(rates, trials, observed_co_solves):
    """Probability of seeing zero co-solves if instances are independent.

    The 0/60 transfer result is only informative if the experiment could have
    detected transfer. Under independence the expected number of co-solves is
    trials * sum_{i<j} p_i p_j, and P(0) = exp(-expectation) in the Poisson
    limit. If that probability is high the design cannot distinguish
    "no transfer" from "independent lotteries", and the finding must be
    reported as underpowered rather than negative.
    """
    expectation = 0.0
    for i in range(len(rates)):
        for j in range(i + 1, len(rates)):
            expectation += trials * rates[i] * rates[j]
    prob_zero = math.exp(-expectation)
    return {
        "expected_co_solves_under_independence": expectation,
        "p_zero_co_solves_under_independence": prob_zero,
        "observed_co_solves": observed_co_solves,
        "design_can_detect_transfer": prob_zero < 0.2,
    }


def main():
    fol = draw_foliations(K, SEED)
    print(f"pre-registered: K={K} foliations, seed={SEED}, max_steps={MAX_STEPS}")
    print("foliations drawn once and applied to every N; no selection\n")

    instances = {}
    for N in NS:
        _cnf, holo, pv, qv = v19.factor_cnf(N)
        instances[N] = (holo, pv, qv)
        print(f"  N={N}: {len(holo.variables)} vars, {len(holo.clauses)} clauses")

    matrix = {N: [] for N in NS}
    t0 = time.perf_counter()
    for i, f in enumerate(fol):
        row = {}
        for N in NS:
            holo, pv, qv = instances[N]
            r = run_foliation(
                holo, pv, qv, f["params"], f["h"], f["selector_rate"],
                f["boundary_release_rate"], f["truth_gain"], f["mode"],
                f["perturbation"], max_steps=MAX_STEPS,
            )
            ok = (
                r["p_hat"] is not None and r["q_hat"] is not None
                and r["p_hat"] * r["q_hat"] == N
                and 1 < r["p_hat"] < N and 1 < r["q_hat"] < N
            )
            row[N] = (ok, r["steps"])
            matrix[N].append((ok, r["steps"]))
        flag = "".join("x" if row[N][0] else "." for N in NS)
        print(f"  [{i:>2}/{K}] " + flag + f"   {time.perf_counter()-t0:>6.0f}s",
              flush=True)

    print("\n=== solve rate per N, fixed foliations, no selection ===")
    print(f"{'N':>5} {'vars':>6} {'solved':>8} {'rate':>7} {'95% CI (Wilson)':>20}")
    summary = {}
    rates = []
    for N in NS:
        rows = matrix[N]
        ok = [s for o, s in rows if o]
        rate = len(ok) / len(rows)
        lo, hi = wilson_interval(len(ok), len(rows))
        rates.append(rate)
        nv = len(instances[N][0].variables)
        print(f"{N:>5} {nv:>6} {len(ok):>4}/{len(rows):<3} {rate:>7.3f} "
              f"  [{lo:.3f}, {hi:.3f}]")
        summary[str(N)] = {"vars": nv, "solved": len(ok), "n": len(rows),
                           "rate": rate, "ci95": [lo, hi], "steps": sorted(ok)}

    print("\n=== power of the transfer test ===")
    co = 0
    for i in range(K):
        if sum(1 for N in NS if matrix[N][i][0]) > 1:
            co += 1
    power = transfer_power(rates, K, co)
    print(f"  observed co-solves (a foliation solving >1 instance): {co}/{K}")
    print(f"  expected co-solves under independence: "
          f"{power['expected_co_solves_under_independence']:.3f}")
    print(f"  P(observe 0 co-solves | independence): "
          f"{power['p_zero_co_solves_under_independence']:.3f}")
    if not power["design_can_detect_transfer"]:
        print("  VERDICT: DESIGN UNDER-POWERED. Report 'transfer not observed',")
        print("           not 'no foliation transfers'.")
    summary["transfer_power"] = power

    print("\n=== transfer matrix: joint solve across N ===")
    print(f"{'pattern (N=' + '/'.join(map(str, NS)) + ')':>28} {'count':>6}")
    pats = {}
    for i in range(K):
        key = "".join("1" if matrix[N][i][0] else "0" for N in NS)
        pats[key] = pats.get(key, 0) + 1
    for key in sorted(pats, key=lambda k: -pats[k]):
        print(f"{key:>28} {pats[key]:>6}")

    Path(__file__).resolve().parent.joinpath(
        "sealed_foliation_results.json"
    ).write_text(
        json.dumps({"seed": SEED, "K": K, "max_steps": MAX_STEPS,
                    "summary": summary,
                    "matrix": {str(N): matrix[N] for N in NS},
                    "patterns": pats}, indent=2)
    )
    print(f"\nwrote {Path(__file__).resolve().parent / 'sealed_foliation_results.json'}")


if __name__ == "__main__":
    main()
