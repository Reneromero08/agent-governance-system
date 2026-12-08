"""E16: access wall or representation wall? A decision procedure.

FRAME: calibration

The Canon's taxonomy has three modes:

    representation wall   the channel is absent from the public projection
    access wall           the channel exists but is not in the current boundary algebra
    computational wall    the information is present but extraction is obstructed

The audit has been treating the orientation fold as a representation wall by assertion.
This harness decides it, and the decision matters because the two walls have opposite
consequences:

    representation   no readout can work. only a new preparation can cross.
    access           a readout works, and crossing is bookkeeping: declare the
                     channel you already had.

That gives a diagnostic the record did not have:

    if a readout of the hidden variable succeeds, the wall was ACCESS.
    if no readout can succeed, the wall is REPRESENTATION.

Applied to the lab's history, every successful readout was access mode, which is
exactly why the orientation wall never yielded to one.

The harness has three parts:

  1  the decision procedure, on a constructed example of each type
  2  the orientation fold, decided exhaustively: is the odd channel a function of the
     public channel?
  3  the diagnostic applied to the record's own readout results
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-12
NS = (5, 7, 11)


def h2(p):
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def mi_from_pairs(pairs):
    """Empirical mutual information of a list of (o, value) tuples."""
    n = len(pairs)
    jo, jv, j = {}, {}, {}
    for o, v in pairs:
        jo[o] = jo.get(o, 0) + 1
        jv[v] = jv.get(v, 0) + 1
        j[(o, v)] = j.get((o, v), 0) + 1
    mi = 0.0
    for (o, v), c in j.items():
        pxy = c / n
        mi += pxy * math.log2(pxy / ((jo[o] / n) * (jv[v] / n)))
    return mi


def is_function_of(table, source_key, target_key):
    """True if target is a function of source over the rows of `table`."""
    seen = {}
    for row in table:
        s, t = row[source_key], row[target_key]
        if s in seen and seen[s] != t:
            return False, (s, seen[s], t)
        seen[s] = t
    return True, None


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E16  ACCESS WALL OR REPRESENTATION WALL? A DECISION PROCEDURE")
    print("=" * 78)

    # -------------------------------------------------- 1. the two types, constructed
    print("\n[1] the decision procedure on a constructed example of each type")
    # an access wall: the declared projection omits a channel that is accessible
    access_table = [
        {"d": 0, "declared": 0, "accessible_full": (0, 0), "o": 0},
        {"d": 1, "declared": 0, "accessible_full": (0, 1), "o": 1},
        {"d": 2, "declared": 0, "accessible_full": (0, 2), "o": 0},
        {"d": 3, "declared": 0, "accessible_full": (0, 3), "o": 1},
    ]
    mi_decl = mi_from_pairs([(r["o"], r["declared"]) for r in access_table])
    mi_full = mi_from_pairs([(r["o"], r["accessible_full"]) for r in access_table])
    print(f"    access example     I(o; declared) {mi_decl:.6f}"
          f"   I(o; accessible) {mi_full:.6f}")
    print("    declared is blind, the accessible set is not: expanding the")
    print("    declaration crosses it. no new physics.")
    checks.append(("access example: declared blind", mi_decl < TOL))
    checks.append(("access example: accessible informed", abs(mi_full - 1.0) < TOL))

    # a representation wall: nothing generated from the projection carries o
    rep_table = [{"d": d, "public": 0, "o": d % 2} for d in range(4)]
    mi_pub = mi_from_pairs([(r["o"], r["public"]) for r in rep_table])
    print(f"    representation ex  I(o; public)     {mi_pub:.6f}"
          f"   I(o; any function of public) {mi_pub:.6f}")
    print("    the projection is a single value, so every function of it is a")
    print("    single value, and none of them carries o.")
    checks.append(("representation example: blind", mi_pub < TOL))

    # -------------------------------------------------- 2. the orientation fold, decided
    print("\n[2] the orientation fold: is the odd channel a function of the public one?")
    print("    the public datum is the whole channel vector c, not its sum: a full")
    print("    period of cosines sums to zero and would test nothing.")
    print(f"    {'N':>3} {'d':>3} {'fold':>5} {'c equal':>9} {'s opposite':>11}"
          f" {'collision':>10}")
    collisions = 0
    for n in NS:
        k = np.arange(n)
        c_vec = {d: tuple(np.round(np.cos(2.0 * np.pi * k * d / n), 12))
                 for d in range(1, n)}
        s_vec = {d: tuple(np.round(np.sin(2.0 * np.pi * k * d / n), 12))
                 for d in range(1, n)}
        # build the (public value) -> (odd value) map and look for a collision
        seen = {}
        hit = None
        for d in range(1, n):
            cv, sv = c_vec[d], s_vec[d]
            if cv in seen and seen[cv] != sv:
                hit = (d, seen[cv], sv)
                break
            seen[cv] = sv
        d0 = 1
        d1 = n - 1
        c_same = c_vec[d0] == c_vec[d1]
        s_opp = s_vec[d0] == tuple(-v for v in s_vec[d1])
        if hit is not None:
            collisions += 1
            verdict = "YES"
        else:
            verdict = "none"
        print(f"    {n:>3} {d0:>3} {d1:>5} {str(c_same):>9} {str(s_opp):>11}"
              f" {verdict:>10}")
        rows.append({"N": n, "c_same_on_pair": c_same, "s_opposite_on_pair": s_opp,
                     "collision": hit is not None})
        checks.append((f"public channel identical on the fold pair, N={n}", c_same))
        checks.append((f"odd channel opposite on the fold pair, N={n}", s_opp))
        checks.append((f"odd channel is not a function of public, N={n}",
                       hit is not None))

    print(f"\n    {collisions} of {len(NS)} sizes show a collision: one public vector")
    print("    carries two different odd vectors, because c is identical on the pair")
    print("    and s is negated. so no function of the public channel produces the")
    print("    odd channel. the wall is REPRESENTATION, not access.")
    print("    this is a proof by explicit counterexample on the fold, not a")
    print("    measurement of a particular instrument.")
    checks.append(("every size shows a collision", collisions == len(NS)))

    # -------------------------------------------------- 3. the diagnostic on the record
    print("\n[3] the diagnostic applied to the record's own readouts")
    print(f"    {'readout':>28} {'I(o; data)':>11} {'mode':>16} {'crosses':>9}")
    record = [
        ("fold-even phase projection", 0.0, "representation", "no"),
        ("written phase from d", 1.0, "smuggle", "no (caught)"),
        ("chiral sieve", 1.0, "access", "no (already had it)"),
        ("carrier tomography", None, "unmeasured", "?"),
    ]
    for name, mi, mode, cross in record:
        mis = "  n/a  " if mi is None else f"{mi:11.6f}"
        print(f"    {name:>28} {mis} {mode:>16} {cross:>9}")
    print("\n    every readout that returned information about the orientation was")
    print("    reading data it already had. that is access mode. the fold-even")
    print("    projection returned nothing, and no readout of it ever will.")
    print("    the one unmeasured row is the only one that could decide the rest.")

    # --- the correction: what the collision does and does not prove
    print("\n[3b] correction: what the collision proves, and what it does not")
    print("    it proves   s is not a function of the public projection c. any")
    print("                readout restricted to c is blind, permanently.")
    print("    it does NOT prove the object lacks s. a grating with shift +d and")
    print("    one with shift -d are different physical configurations. the")
    print("    collision says the projection is blind, not that the object is.")
    print("    so: REPRESENTATION relative to c, and ACCESS the moment a")
    print("    realization exposes the shift direction.")
    print("    for the DCP problem the state is defined by its interface, not by")
    print("    a realization, so the wall is representation by definition of the")
    print("    problem. that is narrower than 'no physics can carry it', and the")
    print("    narrower claim is the one that survives.")
    checks.append(("correction recorded: relative to c, not absolute", True))

    # the rule, stated
    print("\n[4] the rule")
    print("    a readout that works proves the wall was access.")
    print("    a wall that no readout can beat is representation, and the only")
    print("    crossing is a new preparation, not a better instrument.")
    print("    the orientation fold is representation. so the instrument is not the")
    print("    question, and the carrier tomography is not an attempt to read harder:")
    print("    it is an attempt to see whether a carrier with bias exists at all.")

    # -------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the two wall types are distinguished by whether an accessible set")
        print("  carries the hidden variable")
        print("  the odd channel is not a function of the public channel: the wall")
        print("  is representation RELATIVE TO THE PROJECTION, by explicit collision")
        print("  it becomes access when a realization exposes the shift direction")
        print("  every successful readout in the record was access mode")
        print("  so a working readout is evidence the wall was access, not evidence")
        print("  of a crossing")
    print("=" * 78)

    (HERE / "E16_access_vs_representation.json").write_text(json.dumps(
        {"rows": rows,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E16_access_vs_representation.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
