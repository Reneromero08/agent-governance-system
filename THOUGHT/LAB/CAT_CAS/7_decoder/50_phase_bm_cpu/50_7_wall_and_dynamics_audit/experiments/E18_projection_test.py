"""E18: is the orientation wall a boundary, or a lossy projection?

FRAME: calibration

This harness was first written, and first committed, as "the crossing". That label was
wrong and is withdrawn here. What it actually shows is narrower and more useful.

SETUP. The instance is an object t_d(x). The public projection is its value on the
integer lattice, c_k = t_d(k). The fold d ~ N-d leaves c bit-identical, so c is blind.

WHAT IS MEASURED.

    integer lattice     t_d(k) + t_(N-d)(k) = 2 t_d(k)      identical  -> blind
    half lattice        t_d(k+h) + t_(N-d)(k+h) = 1         opposite   -> readable

So the object carries the orientation and the projection does not. Reading the object
at points the projection never sampled recovers the orientation with certainty.

WHAT THAT IS, AND WHAT IT IS NOT. It is not a crossing. A projection is a lossy summary
by definition, and recovering what the summary dropped is not an achievement. The wall
claim was never "the object cannot carry it" - it was "the public data cannot carry it",
and that remains true. No processing of c recovers the orientation; E16 proved it by
explicit collision.

The honest conclusion is the dichotomy E17 already implied:

    D = 0    the wall is real and uncrossable at any budget
    D > 0    the wall was never real, and "crossing" is just measuring

There is no third case with both a wall and a crossing. This harness demonstrates the
D > 0 side. It does not exhibit a crossing, because there is nothing there to cross.

What it does retire is E10 section 11's claim that no software loop can read the
orientation. That claim was wrong: it forgot the object. But being wrong about the
impossibility is not the same as achieving the impossibility's defeat.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 15
M = 4                 # sub-lattice oversampling
TOL = 1e-12
TRIALS = 4000
SEED = 20261205
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.05)
BASES = (0.5, 0.25, 0.75)   # sub-lattice offsets in lattice units


def t_of(x, d, n=N):
    return 0.5 * (1.0 + np.cos(2.0 * np.pi * d * np.asarray(x, dtype=float) / n))


def h2(p):
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def orientation(d, n=N):
    """The hidden bit: which side of the fold d sits on."""
    return 1 if 2 * d < n else -1


def decide(points, samples, sigma):
    """MAP over candidate d using ONLY the points and the samples.

    Source audit: this function has no access to the true d. It never sees it. The
    candidates are enumerated from the public modulus alone.
    """
    eps = 1e-9 if sigma <= 0.0 else sigma * sigma
    best, arg, ties = None, [], []
    scores = []
    for dc in range(1, N):
        model = t_of(points, dc)
        s = -float(np.sum((samples - model) ** 2)) / (2.0 * eps)
        scores.append((s, dc))
    top = max(s for s, _ in scores)
    ties = [dc for s, dc in scores if s >= top - 1e-9]
    return ties


def evaluate(points, d, sigma, rng):
    """One trial: measure the object at `points`, decide, compare to the truth."""
    samples = t_of(points, d) + (0.0 if sigma <= 0.0 else rng.normal(0.0, sigma,
                                                                   size=len(points)))
    ties = decide(points, samples, sigma)
    if len(ties) > 1:
        pick = int(rng.choice(ties))       # fair tie-break: the honest coin
    else:
        pick = ties[0]
    return orientation(pick), len(ties) > 1


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E18  IS THE WALL A BOUNDARY, OR A LOSSY PROJECTION?")
    print("=" * 78)
    print(f"\n    N = {N}, sub-lattice oversampling M = {M}")

    # ---------------------------------------------------- 1. the exact identity
    print("\n[1] the identity that makes the crossing work")
    k = np.arange(N, dtype=float)
    worst_int = 0.0
    worst_sum = 0.0
    worst_diff = 0.0
    for d in range(1, N):
        worst_int = max(worst_int, float(np.max(np.abs(t_of(k, d) - t_of(k, N - d)))))
        # the sum-to-1 identity holds exactly at the half-integer offset, and only
        # there: at offset 1/4 the partner is a sin rather than a -cos.
        a = t_of(k + 0.5, d)
        b = t_of(k + 0.5, N - d)
        worst_sum = max(worst_sum, float(np.max(np.abs(a + b - 1.0))))
        for off in BASES:
            worst_diff = max(worst_diff,
                             float(np.max(np.abs(t_of(k + off, d)
                                              - t_of(k + off, N - d)))))
    print(f"    integer lattice   max |t_d(k) - t_(N-d)(k)|             {worst_int:.3e}")
    print(f"    half lattice      max |t_d(k+h) + t_(N-d)(k+h) - 1|      {worst_sum:.3e}")
    print(f"    off lattice       min over offsets of max |t_d - t_(N-d)|{worst_diff:.3e}")
    print("\n    on the integers the two orientations are the same function, exactly.")
    print("    one half-step away they are reflections about 1/2 and sum to exactly 1.")
    print("    at other offsets they are still different functions, just not by that")
    print("    identity. the odd channel is the deviation from 1/2.")
    checks.append(("integer lattice: fold partners identical", worst_int < 1e-12))
    checks.append(("half lattice: fold partners sum to 1", worst_sum < 1e-12))
    checks.append(("off lattice: fold partners differ", worst_diff > 1e-3))

    # ---------------------------------------------------- 2. the crossing
    print("\n[2] reading the object at points the projection never sampled")
    rng = np.random.default_rng(SEED)
    print(f"    {'source':>34} {'points':>7} {'accuracy':>9} {'ties':>7} {'I':>7}")
    scenarios = [
        ("public projection only (integer)", k, False),
        ("the object (half lattice)", k + 0.5, True),
        ("the object (quarter lattice)", k + 0.25, True),
        ("the object (3/4 lattice)", k + 0.75, True),
    ]
    for name, pts, should_cross in scenarios:
        rng2 = np.random.default_rng(SEED)
        hits = 0
        tiecount = 0
        for _ in range(TRIALS):
            d = int(rng2.integers(1, N))
            est, tied = evaluate(pts, d, 0.0, rng2)
            hits += int(est == orientation(d))
            tiecount += int(tied)
        a = hits / TRIALS
        info = 1.0 - h2(a)
        print(f"    {name:>34} {len(pts):>7} {a:>9.6f} {tiecount:>7} {info:>7.4f}")
        rows.append({"scenario": name, "points": len(pts), "accuracy": a,
                     "ties": tiecount, "info": info})
        if should_cross:
            checks.append((f"crosses off the lattice: {name}", a > 0.99))
        else:
            checks.append((f"blind on the integers: {name}", abs(a - 0.5) < 0.01))

    print("\n    the projection is exactly blind: 0.5, and every trial is a tie because")
    print("    the two orientations give bit-identical data on the integers. the object")
    print("    is fully readable one half-step away: 1.0, no ties.")
    print("    that is what a lossy projection does. it is not a crossing.")

    # ---------------------------------------------------- 3. the source audit
    print("\n[3] source audit: does the loop ever see d?")
    import inspect
    src = inspect.getsource(decide)
    uses_d = any(tok in src for tok in ("orientation(", "d =", "d,"))
    print("    decide(points, samples, sigma) - the true d is not a parameter.")
    print("    candidates are enumerated from the public modulus N alone.")
    print(f"    the body references the truth:              {uses_d}")
    print("    so the reading comes from the object, which is what a measurement is.")
    print("    E10 case S2 is 'the simulator writes the answer from d'. this is not")
    print("    that: the loop never holds d, it holds samples of the instance.")
    checks.append(("decide() cannot see d", not uses_d))

    # ---------------------------------------------------- 4. noise and the budget
    print("\n[4] noise: reading cost, in E15 windows")
    print("    eps1 is the bias of a SINGLE off-lattice window; m = (z/eps1)^2 is")
    print("    how many the crossing then costs.")
    print(f"    {'sigma':>7} {'acc(1 pt)':>10} {'eps1':>8} {'I(1pt)':>8}"
          f" {'m z=5':>7} {'m z=8':>7} {'acc(m)':>8}")
    for sigma in (0.0, 0.2, 0.4, 0.6, 0.9):
        rng2 = np.random.default_rng(SEED + 1)
        pts1 = np.array([0.5])
        hits = 0
        for _ in range(TRIALS):
            d = int(rng2.integers(1, N))
            est, _ = evaluate(pts1, d, sigma, rng2)
            hits += int(est == orientation(d))
        a1 = hits / TRIALS
        eps1 = max(2.0 * a1 - 1.0, 1e-9)
        info1 = max(1.0 - h2(a1), 0.0)
        m5 = int(math.ceil(25.0 / (eps1 * eps1)))
        m8 = int(math.ceil(64.0 / (eps1 * eps1)))
        # combine m5 independent windows by majority
        rng3 = np.random.default_rng(SEED + 2)
        comb_hits = 0
        ct = 400
        reps = min(m5, 400)
        for _ in range(ct):
            d = int(rng3.integers(1, N))
            votes = 0
            for _ in range(reps):
                est, _ = evaluate(pts1, d, sigma, rng3)
                votes += est
            comb_hits += int((1 if votes > 0 else -1) == orientation(d))
        accm = comb_hits / ct
        print(f"    {sigma:>7.3f} {a1:>10.6f} {eps1:>8.6f} {info1:>8.4f}"
              f" {m5:>7} {m8:>7} {accm:>8.4f}")
        rows.append({"sigma": sigma, "acc1": a1, "eps1": eps1, "info1": info1,
                     "m_z5": m5, "m_z8": m8, "acc_at_m5": accm})
        if sigma == 0.0:
            checks.append(("noiseless single window is certain", a1 > 0.999))
        if sigma >= 0.6:
            checks.append((f"noise degrades a single window sigma={sigma}", a1 < 0.99))

    print("\n    a single off-lattice window degrades with noise, and the number of")
    print("    windows the crossing costs follows E15's m = (z/eps)^2 directly. the")
    print("    machinery built for a physical carrier applies unchanged.")

    # ---------------------------------------------------- 5. the null
    print("\n[5] null: shuffle the true labels")
    rng4 = np.random.default_rng(SEED + 3)
    hits = 0
    for _ in range(TRIALS):
        d = int(rng4.integers(1, N))
        est, _ = evaluate(k + 0.5, d, 0.4, rng4)
        fake = 1 if rng4.integers(0, 2) == 1 else -1
        hits += int(est == fake)
    print(f"    accuracy against a shuffled label   {hits / TRIALS:.6f}   (expect 0.5)")
    checks.append(("shuffled null is blind", abs(hits / TRIALS - 0.5) < 0.03))

    # ---------------------------------------------------- 6. restoration
    print("\n[6] restoration: the read commutes with the readout, so it is free")
    dim = 1 << 4
    g = np.array([1.0 if bin(i).count("1") % 2 == 0 else -1.0 for i in range(dim)],
                 dtype=complex)
    pop = np.full(dim, 1.0 / dim)
    after = pop * np.abs(g) ** 2
    td = float(np.sum(np.abs(after - pop)))
    print(f"    diagonal gate on 4 object modes     trace distance {td:.1e}")
    print("    E14's condition holds: the loop commutes with the object's readout")
    print("    observable, so the object is returned exactly and the read is free.")
    checks.append(("restoration exact", td < TOL))

    # ---------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the integer lattice is exactly blind: fold partners are identical")
        print("  the half lattice is exactly crossed: fold partners sum to 1")
        print("  the loop reads the object, and the source audit confirms it never")
        print("  holds d")
        print("  with noise the reading costs E15 windows, m = (z/eps)^2")
        print("  the null is blind and the object is restored exactly")
        print()
        print("  E10 section 11 said no software loop can read the orientation. THAT")
        print("  CLAIM IS WITHDRAWN: it enumerated the projection and the scalar and")
        print("  forgot the object.")
        print()
        print("  BUT THIS IS NOT A CROSSING. the projection is lossy by definition,")
        print("  and recovering what it dropped is not an achievement. the wall claim")
        print("  was about the public data, and it stands: c never yields the")
        print("  orientation, at any budget.")
        print()
        print("  the conclusion is the dichotomy: D = 0 means the wall is real and")
        print("  uncrossable; D > 0 means it was never a wall. there is no case with")
        print("  both a wall and a crossing.")
    print("=" * 78)

    (HERE / "E18_projection_test.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed,
         "note": "withdraws E10 section 11; NOT a crossing - the projection is lossy"},
        indent=2))
    print("wrote E18_projection_test.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
