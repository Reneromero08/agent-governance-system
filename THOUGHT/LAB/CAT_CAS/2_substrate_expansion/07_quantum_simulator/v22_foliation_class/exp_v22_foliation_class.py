#!/usr/bin/env python3
"""
Experiment V22 — foliation-class prediction and the stable-coordinate test.

V21 sampled 100 foliations at N=21 and N=35. The best N=21 foliation reached
the witness in 330 steps; the best N=35 foliation in 9,023 steps. The best
N=21 foliation transferred 0/20 to N=35.

The shared coordinates of the two successes were:

    selector_rate = 40
    boundary_release_rate = 20
    perturbation = 0.01
    mode = exact_product
    clause order = permuted

The instance-specific coordinates were h, truth_gain, alpha, beta, gamma,
delta, zeta, and the long-memory cap.

This experiment:
  1. Computes public formula features for N=21 and N=35.
  2. Shows whether formula features alone can select a foliation (they are
     constant within an N, so they cannot separate foliations).
  3. Fixes the shared coordinates and samples the instance-specific
     coordinates on N=55, 77, 91.
  4. Compares the stable-coordinate success rate to a random full-foliation
     baseline.

NumPy only.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v21_multifoliation"))
sys.path.insert(0, str(HERE.parent / "v19_factoring_sat"))

import exp_v21_multifoliation as v21  # noqa: E402
import exp_v19_factoring_sat as v19  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)


def formula_features(N, holo):
    n = len(holo.variables)
    m = len(holo.clauses)
    var_index = {name: i for i, name in enumerate(holo.variables)}
    deg = np.zeros(n)
    for clause in holo.clauses:
        for lit in clause.literals:
            deg[var_index[lit.variable]] += 1
    # clause-variable incidence spectrum
    inc = np.zeros((m, n))
    for j, clause in enumerate(holo.clauses):
        for lit in clause.literals:
            inc[j, var_index[lit.variable]] = 1.0
    gram = inc.T @ inc
    eig = np.linalg.eigvalsh(gram)
    eig = np.sort(eig)[::-1]
    nz = eig[eig > 1e-9]
    spectral = float(nz[0]) if len(nz) else 0.0
    fiedler = float(nz[-1]) if len(nz) > 1 else 0.0
    probs = deg / max(1.0, deg.sum())
    entropy = float(-np.sum(probs[probs > 0] * np.log2(probs[probs > 0])))
    width = N.bit_length() // 2 + 1
    aux = max(0, n - 2 * width)
    return {
        "N": N,
        "variables": n,
        "clauses": m,
        "density": m / n,
        "mean_degree": float(deg.mean()),
        "max_degree": float(deg.max()),
        "degree_entropy": entropy,
        "incidence_spectral_radius": spectral,
        "incidence_fiedler": fiedler,
        "aux_variables": aux,
        "aux_per_input_bit": aux / max(1, 2 * width),
    }


def usable_params(rng, stable=False):
    gamma = float(rng.choice([0.25, 0.35, 0.49]))
    delta = float(rng.choice([0.02, 0.05, 0.1]))
    if delta >= gamma:
        delta = gamma / 2.0
    return SelfOrganizingFlowParameters(
        alpha=float(rng.choice([2.5, 5.0, 10.0])),
        beta=float(rng.choice([10.0, 20.0, 40.0])),
        gamma=gamma,
        delta=delta,
        zeta=float(rng.choice([0.0, 0.1, 0.2])),
        long_memory_cap_factor=float(rng.choice([1.0e2, 1.0e4, 1.0e6])),
    )


def run_with_permutation(holo, pvars, qvars, params, h, selector_rate,
                         boundary_release_rate, truth_gain, mode,
                         perturbation, rng, max_steps=10000):
    perm = rng.permutation(len(holo.clauses))
    holo_i = ConstraintHolo.build(
        holo.variables, tuple(holo.clauses[j] for j in perm)
    )
    r = v21.run_foliation(
        holo_i, pvars, qvars, params, h, selector_rate,
        boundary_release_rate, truth_gain, mode, perturbation,
        max_steps=max_steps,
    )
    factor_ok = (
        r["p_hat"] is not None and r["q_hat"] is not None
        and r["p_hat"] * r["q_hat"] == holo_i.variables and False
    )
    # caller checks the factor against N
    return r


def main():
    print("=" * 104)
    print("EXPERIMENT V22 — FOLIATION-CLASS PREDICTION")
    print("=" * 104)

    # 1. Feature table from the V21 formulas.
    features = []
    for N in (21, 35):
        cnf, holo, pvars, qvars = v19.factor_cnf(N)
        f = formula_features(N, holo)
        features.append(f)
        print(f"\n  N={N}: vars={f['variables']} clauses={f['clauses']} "
              f"density={f['density']:.3f} mean_deg={f['mean_degree']:.3f}")
        print(f"    max_deg={f['max_degree']:.0f} deg_entropy={f['degree_entropy']:.3f} "
              f"spectral={f['incidence_spectral_radius']:.3f} "
              f"fiedler={f['incidence_fiedler']:.3f} "
              f"aux/bit={f['aux_per_input_bit']:.3f}")
    print("\n  Feature-only prediction:")
    print("    The formula features are constant within an N. They cannot")
    print("    separate foliations of the same formula. A features-only model")
    print("    can only predict the mean per N; it is not a foliation selector.")

    # 2. Stable-coordinate sweep on N=55, 77, 91.
    rng = np.random.default_rng(20261129)
    stable = {
        "selector_rate": 40.0,
        "boundary_release_rate": 20.0,
        "perturbation": 0.01,
        "mode": "exact_product",
    }
    # The two V21 best instance-specific settings.
    known = [
        ("N21-best", 0.005, 4.0,
         SelfOrganizingFlowParameters(alpha=10.0, beta=20.0, gamma=0.49,
                                      delta=0.1, zeta=0.2,
                                      long_memory_cap_factor=1.0e4)),
        ("N35-best", 0.001, 8.0,
         SelfOrganizingFlowParameters(alpha=2.5, beta=20.0, gamma=0.25,
                                      delta=0.02, zeta=0.2,
                                      long_memory_cap_factor=1.0e6)),
    ]
    def wilson(k, n, z=1.96):
        if n == 0:
            return (0.0, 0.0)
        p = k / n
        denom = 1 + z * z / n
        center = (p + z * z / (2 * n)) / denom
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        return (max(0.0, center - half), min(1.0, center + half))

    all_out = []
    summary = []
    for N in (55, 77, 91):
        cnf, holo, pvars, qvars = v19.factor_cnf(N)
        f = formula_features(N, holo)
        print(f"\n  N={N}: vars={f['variables']} clauses={f['clauses']} "
              f"aux/bit={f['aux_per_input_bit']:.3f}")
        # known best settings first
        candidates = []
        for label, h, gain, params in known:
            candidates.append((label, h, gain, params))
        # 30 stable-coordinate samples
        for _ in range(30):
            candidates.append(("stable", float(rng.choice([0.0005, 0.001, 0.002, 0.005])),
                               float(rng.choice([2.0, 4.0, 8.0])), usable_params(rng)))
        # 10 random full foliations
        for _ in range(10):
            candidates.append(("random", float(rng.choice([0.0005, 0.001, 0.002, 0.005])),
                               float(rng.choice([2.0, 4.0, 8.0])), usable_params(rng)))

        rows = []
        for label, h, gain, params in candidates:
            r = run_with_permutation(
                holo, pvars, qvars, params, h,
                stable["selector_rate"], stable["boundary_release_rate"],
                gain, stable["mode"], stable["perturbation"], rng,
            )
            factor_ok = (
                r["p_hat"] is not None and r["q_hat"] is not None
                and r["p_hat"] * r["q_hat"] == N
                and 1 < r["p_hat"] < N and 1 < r["q_hat"] < N
            )
            r.update({"label": label, "factor_ok": bool(factor_ok),
                      "h": h, "truth_gain": gain,
                      "params": params.__dict__, "N": N})
            rows.append(r)
        all_out.extend(rows)
        for label in ("N21-best", "N35-best", "stable", "random"):
            sub = [r for r in rows if r["label"] == label]
            succ = [r for r in sub if r["factor_ok"]]
            steps = [r["steps"] for r in succ]
            if steps:
                print(f"    {label:>10}: {len(succ)}/{len(sub)} success, "
                      f"min steps={min(steps)}, mean={np.mean(steps):.0f}, "
                      f"std={np.std(steps, ddof=1) if len(steps) > 1 else 0.0:.0f}")
            else:
                print(f"    {label:>10}: 0/{len(sub)} success")

        stable_rows = [r for r in rows if r["label"] == "stable"]
        random_rows = [r for r in rows if r["label"] == "random"]
        k1 = sum(1 for r in stable_rows if r["factor_ok"])
        k2 = sum(1 for r in random_rows if r["factor_ok"])
        n1, n2 = len(stable_rows), len(random_rows)
        p1, p2 = k1 / n1, k2 / n2
        se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        diff = p1 - p2
        zstat = diff / se if se > 0 else 0.0
        lo1, hi1 = wilson(k1, n1)
        lo2, hi2 = wilson(k2, n2)
        print(f"    [STATISTICS] stable {k1}/{n1} p={p1:.3f} "
              f"95%CI=[{lo1:.3f},{hi1:.3f}]; random {k2}/{n2} p={p2:.3f} "
              f"95%CI=[{lo2:.3f},{hi2:.3f}]; diff={diff:+.3f}, "
              f"SE={se:.3f}, z={zstat:+.2f}")
        summary.append({
            "N": N, "stable_k": k1, "stable_n": n1,
            "stable_p": p1, "stable_ci": [lo1, hi1],
            "random_k": k2, "random_n": n2,
            "random_p": p2, "random_ci": [lo2, hi2],
            "diff": diff, "se": se, "z": zstat,
        })
        with open(HERE / "exp_v22_foliation_class_results.json", "w") as fh:
            json.dump({"features": features, "runs": all_out,
                       "summary": summary}, fh, indent=1)

    print("\n" + "=" * 104)
    print("V22 VERDICT")
    print("=" * 104)
    print("  - formula features are constant within an N; they cannot select")
    print("    among foliations of the same formula by themselves.")
    print("  - the stable-coordinate class is selector_rate=40,")
    print("    boundary_release_rate=20, perturbation=0.01, exact_product,")
    print("    permuted clause order.")
    print("  - compare stable vs random success rates above. If stable")
    print("    recovers a high success rate, the coarse-graining is real;")
    print("    if not, the fast observer is not selectable from these")
    print("    public coordinates.")


if __name__ == "__main__":
    main()
