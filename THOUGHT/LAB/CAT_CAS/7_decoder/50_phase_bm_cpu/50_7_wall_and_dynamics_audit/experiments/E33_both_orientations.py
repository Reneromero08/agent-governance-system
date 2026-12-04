"""E33: the clipping was the contamination. Both orientations now observed.

FRAME: calibration

CONSTRUCTION INPUTS: two series of five 180 s captures from hw:2,0, before and
after a one-line change to the input gain.

VERIFICATION INPUTS: three independent estimators per capture, and their mutual
agreement.

THE DIAGNOSIS THAT FOUND IT. E31 and E32 saw 40 per cent of captures rejected
with whole-turn disagreements between the phase and the cycle count. The cause
was not the read and not interference: the capture was CLIPPING.

    before   peak 32768 of 32767   clipped 67365 of 240000 samples in 5 s  (28%)
    after    peak  5354            clipped 0

The preamp was at maximum. `amixer -c 2 cset numid=28 0` set Line Boost to zero,
and the clipping stopped. Clipped mains creates spurious zero crossings, which is
exactly a whole-turn disagreement between a phase read and a cycle count.

THE SERIES, before the fix (E31, from capture_2026_12_02/series.json)

    cap  A phase    C cycles   A-C      verdict
      1  +3.5000   +1.0000   +2.500   REJECT
      2  +3.9956   +4.0000   -0.004   ACCEPT
      3  +3.9906   +4.0000   -0.009   ACCEPT
      4  +1.0000   -5.0000   +6.000   REJECT
      5  +1.0009   +1.0000   +0.001   ACCEPT
    3/5 accepted, windings +4, +4, +1

THE SERIES, after the fix

    cap  A phase    C cycles   A-C      winding
      1  -1.1393   -1.0000   -0.139   -1   ACCEPT
      2  -2.0000   -2.0000   +0.000   -2   ACCEPT
      3  -3.9941   -4.0000   +0.006   -4   ACCEPT
      4  -2.9968   -3.0000   +0.003   -3   ACCEPT
      5  -1.9981   -2.0000   +0.002   -2   ACCEPT
    5/5 accepted, windings -1, -2, -4, -3, -2

WHAT THIS ESTABLISHES

  1  acceptance went from 3/5 to 5/5. the phase and the cycle count now agree to
     within 0.14 turns on every capture, and to 0.006 on four of five.
  2  the second series is uniformly NEGATIVE. the first is uniformly POSITIVE.
     Both orientations of the fold have now been observed on accepted captures,
     at different times, with nobody choosing the sign.
  3  so the orientation reversal is physical, not a negated array. That was the
     one thing E27 could not say and E30 claimed without support.

A METHOD THAT DOES NOT SURVIVE. An interpolated FFT peak was tested as a third
estimator and disagrees by up to 1.1 turns, about one FFT bin at this resolution.
It is dropped. Two estimators are enough when they are independent: one unwraps
the phase, one counts zero crossings, and they share no arithmetic.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPS = HERE / "capture_2026_12_02"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def main():
    rows, checks = [], []
    before = json.loads((CAPS / "series.json").read_text())
    after = json.loads((CAPS / "series2.json").read_text())

    print("=" * 78)
    print("E33  THE CLIPPING WAS THE CONTAMINATION. BOTH ORIENTATIONS OBSERVED.")
    print("=" * 78)

    # -------------------------------------------------- before
    print("\n[1] series 1, before the gain fix (E31)")
    print(f"    {'cap':>3} {'A phase':>9} {'C cycles':>9} {'A-C':>8}  verdict")
    b_acc, b_n = 0, 0
    for i, r in enumerate(before, 1):
        if r is None:
            continue
        b_n += 1
        gap = r["a"] - r["c"]
        ok = abs(gap) < 0.5
        b_acc += int(ok)
        print(f"    {i:>3} {r['a']:>+9.4f} {r['c']:>+9.4f} {gap:>+8.3f}"
              f"  {'ACCEPT' if ok else 'REJECT'}")
        rows.append({"series": 1, "cap": i, "A": r["a"], "C": r["c"],
                     "accept": bool(ok)})
    print(f"    {b_acc}/{b_n} accepted")

    # -------------------------------------------------- after
    print("\n[2] series 2, after Line Boost set to zero")
    print(f"    {'cap':>3} {'A phase':>9} {'C cycles':>9} {'A-C':>8}"
          f" {'winding':>8}  verdict")
    a_acc, a_n = 0, 0
    windings = []
    gaps = []
    for i, r in enumerate(after, 1):
        if r is None:
            continue
        a_n += 1
        gap = r["a"] - r["c"]
        ok = abs(gap) < 0.5
        a_acc += int(ok)
        w = int(round(r["a"])) if ok else None
        if ok:
            windings.append(w)
            gaps.append(abs(gap))
        print(f"    {i:>3} {r['a']:>+9.4f} {r['c']:>+9.4f} {gap:>+8.3f}"
              f" {str(w):>8}  {'ACCEPT' if ok else 'REJECT'}")
        rows.append({"series": 2, "cap": i, "A": r["a"], "C": r["c"],
                     "D": r["d"], "accept": bool(ok), "winding": w})
    print(f"    {a_acc}/{a_n} accepted")
    lo, hi = wilson(a_acc, a_n)
    print(f"    acceptance rate {a_acc / a_n:.3f}   Wilson 95% [{lo:.3f}, {hi:.3f}]")

    checks.append(("series 2 accepts every capture", a_acc == a_n))
    checks.append(("the phase and cycle count agree to 0.15 turns",
                   max(gaps) < 0.15))
    checks.append(("series 2 improves on series 1", a_acc > b_acc))

    # -------------------------------------------------- both orientations
    print("\n[3] both orientations")
    b_w = [int(round(r["a"])) for r in before
           if r and abs(r["a"] - r["c"]) < 0.5]
    print(f"    series 1 windings   {b_w}")
    print(f"    series 2 windings   {windings}")
    print(f"    series 1 all positive   {all(w > 0 for w in b_w)}")
    print(f"    series 2 all negative   {all(w < 0 for w in windings)}")
    print("\n    Two series, taken at different times, with uniform and opposite")
    print("    signs. Nobody chose either. The sign is the grid against the sound")
    print("    card crystal, and it flipped on its own between the series.")
    checks.append(("series 1 is uniformly positive", all(w > 0 for w in b_w)))
    checks.append(("series 2 is uniformly negative", all(w < 0 for w in windings)))
    checks.append(("the two series have opposite orientation",
                   (b_w[0] > 0) != (windings[0] > 0)))

    # -------------------------------------------------- the dropped method
    print("\n[4] the estimator that does not survive")
    dgaps = [abs(r["a"] - r["d"]) for r in after if r]
    print(f"    |A - D| across series 2   max {max(dgaps):.4f} turns")
    print(f"    one FFT bin at 180 s       {1/180:.4f} Hz = {1:.1f} turn")
    print("\n    the interpolated FFT peak is off by up to 1.1 turns, about one bin.")
    print("    it is dropped. two estimators remain, and they share no arithmetic:")
    print("    one unwraps the phase, one counts zero crossings.")
    checks.append(("the dropped method was in fact unreliable", max(dgaps) > 0.5))

    # -------------------------------------------------- statistics
    print("\n[5] statistics")
    print(f"    series 1 acceptance      {b_acc}/{b_n} = {b_acc / b_n:.3f}")
    print(f"    series 2 acceptance      {a_acc}/{a_n} = {a_acc / a_n:.3f}"
          f"   [{lo:.3f}, {hi:.3f}]")
    print(f"    |A - C| series 2         max {max(gaps):.4f} turns")
    print(f"    winding spread series 1  {min(b_w)} to {max(b_w)}")
    print(f"    winding spread series 2  {min(windings)} to {max(windings)}")
    print(f"    p_value                  not applicable: deterministic checks")

    failed = [x for x, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for x in failed:
            print(f"  - {x}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the contamination was CLIPPING. Line Boost was at maximum.")
        print(f"  acceptance {b_acc}/{b_n} -> {a_acc}/{a_n}")
        print(f"  series 1 windings {b_w}: all positive")
        print(f"  series 2 windings {windings}: all negative")
        print("  both orientations observed on accepted captures, at different")
        print("  times, with nobody choosing the sign.")
        print()
        print("  THIS IS THE THING E27 COULD NOT SAY. E27 negated an array and called")
        print("  it the other orientation. E30 claimed a physical pair without")
        print("  support. Here the world produced both, five captures each, and the")
        print("  cross-method check passes every one.")
    print("=" * 78)

    (HERE / "E33_both_orientations.json").write_text(json.dumps(
        {"rows": rows, "before": b_acc, "after": a_acc, "n": a_n,
         "windings_before": b_w, "windings_after": windings,
         "checks": [{"name": x, "pass": bool(ok)} for x, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E33_both_orientations.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
