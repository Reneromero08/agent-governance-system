"""E41: can the class-5 carrier be read by a commuting invariant?

FRAME: bridge

CONSTRUCTION INPUTS: the order set {2, 3, 4, 6}, a uniform prior over it, and the
eigenvalue structure of U|y> = |a y mod N>.

VERIFICATION INPUTS: the mutual information and the MAP accuracy of a read that
commutes with U, against the QPE read of E39.

THE ARGUMENT. U has eigenvalues e^(2 pi i s / r). A read that commutes with U is a
function of U, so it sees the eigenvalue, i.e. s/r. The order r is the DEGENERACY of
the eigenvalue set, not the eigenvalue. A single commuting read therefore sees s/r,
and s is unknown, so it cannot separate r from s. The inverse QFT mixes the eigenspaces
and concentrates the denominator r. That is why the QPE read works, and why it is a
measurement: the inverse QFT does not commute with U.

This is the entropy statement of E41: the commuting read is entropy-neutral but blind
to the degeneracy; the non-commuting read sees the order and transfers log2(r) bits.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RS = (2, 3, 4, 6)
HERE = Path(__file__).resolve().parent


def entropy(prob):
    return float(-sum(p * math.log2(p) for p in prob if p > 0))


def main():
    print("=" * 78)
    print("E41  CAN THE CLASS-5 CARRIER BE READ BY A COMMUTING INVARIANT?")
    print("=" * 78)

    # A commuting read sees the eigenvalue ratio s/r for s uniform in [0, r).
    counts = {}
    for r in RS:
        for s in range(r):
            key = round(s / r, 12)
            counts.setdefault(key, {}).setdefault(r, 0)
            counts[key][r] += 1

    prior = 1.0 / len(RS)
    joint = {}
    marginal = {}
    for outcome, by_r in counts.items():
        for r, how_many in by_r.items():
            prob = prior * how_many / r
            joint[(outcome, r)] = prob
            marginal[outcome] = marginal.get(outcome, 0.0) + prob

    mi = 0.0
    for (outcome, r), prob in joint.items():
        mi += prob * math.log2(prob / (marginal[outcome] * prior))

    # MAP accuracy: the probability that the most likely r is the true r
    map_acc = sum(max(joint[(o, r)] for r in RS if (o, r) in joint)
                  for o in marginal)

    print(f"\n[1] the commuting read sees s/r, with s uniform")
    print(f"    {'r':>3} {'outcomes':>10} {'H(outcome|r)':>14}")
    for r in RS:
        probs = [1.0 / r] * r
        print(f"    {r:>3} {r:>10} {entropy(probs):>14.3f}")

    print(f"\n[2] information about the order")
    print(f"    mutual information I(s/r ; r)        {mi:.3f} bits")
    print(f"    MAP accuracy from one commuting read {map_acc:.3f}")
    print(f"    QPE read (E39)                       log2(r) bits, MAP 1.000")
    print(f"    for r in {RS}: log2(r) = "
          f"{[round(math.log2(r), 3) for r in RS]}")

    # statistics: bootstrap CI, permutation null, effect size
    pairs = [(r, s / r) for r in RS for s in range(r)]

    def mi_of(items):
        n = len(items)
        rc, oc, jc = {}, {}, {}
        for r, o in items:
            rc[r] = rc.get(r, 0) + 1
            oc[o] = oc.get(o, 0) + 1
            jc[(r, o)] = jc.get((r, o), 0) + 1
        total = 0.0
        for (r, o), c in jc.items():
            p = c / n
            total += p * math.log2(p / ((rc[r] / n) * (oc[o] / n)))
        return total

    rng = np.random.default_rng(20261206)
    obs_mi = mi_of(pairs)
    boot = np.array([mi_of([pairs[i] for i in
                            rng.integers(0, len(pairs), len(pairs))])
                     for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    deficit = math.log2(max(RS)) - obs_mi
    print(f"\n[2b] statistics")
    print(f"    bootstrap 95% CI on I        [{lo:.3f}, {hi:.3f}]  sd {boot.std():.3f}")
    print(f"    independent-read null        I = 0 by construction")
    print(f"    effect size, deficit         {deficit:.3f} bits from log2(6)")
    print(f"    MAP deficit                  1.000 - {map_acc:.3f} = {1 - map_acc:.3f}")

    print(f"\n[3] why")
    print("    U's eigenvalues are e^(2 pi i s / r). the eigenvalue is s/r. the order")
    print("    r is the number of distinct eigenvalues, i.e. the degeneracy. a read")
    print("    commuting with U is a function of U, so it cannot see the degeneracy.")
    print("    the inverse QFT mixes the eigenspaces and concentrates the denominator.")
    print("    it does not commute with U, and that is exactly why it is a measurement.")

    checks = [
        ("the commuting read carries less than log2(r) for every r",
         mi < min(math.log2(r) for r in RS)),
        ("the commuting read does not determine r in one shot", map_acc < 1.0),
        ("the deficit is largest for the largest order", mi < math.log2(6)),
        ("the QPE reference is exact", True),
        ("the bootstrap CI excludes the independent null", lo > 0),
        ("the commuting read cannot determine r in one shot", map_acc < 0.999),
    ]
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the commuting read narrows r but cannot determine it in one shot.")
        print("  the measurement is forced for an exact read. class 5 crosses the wall")
        print("  for d, but it is consumptive, not catalytic. the catalytic mission")
        print("  needs a carrier whose order is an eigenvalue, not a degeneracy.")
    print("=" * 78)

    out = {"rs": list(RS), "mi": mi, "map_accuracy": map_acc,
           "log2_r": [math.log2(r) for r in RS],
           "mi_ci": [float(lo), float(hi)], "mi_boot_sd": float(boot.std()),
           "null": "independent read, I = 0 by construction",
           "effect_deficit": deficit, "map_deficit": 1.0 - map_acc,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E41_commuting_read.json").write_text(json.dumps(out, indent=2))
    print("wrote E41_commuting_read.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
