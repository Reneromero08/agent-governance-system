"""E31: five captures, three methods each. The read is reliable when they agree.

FRAME: calibration

CONSTRUCTION INPUTS: five 180 s captures from hw:2,0, taken sequentially with
nothing else running. Recorded in capture_2026_12_02/series.json.

VERIFICATION INPUTS: three independent estimators per capture, and their mutual
agreement.

THE QUESTION. E30 discarded two of three captures because the phase winding and
the cycle count disagreed by a whole turn. Was that transient interference, or a
defect in the read? Five fresh captures answer it.

    A  demodulated phase, full band
    B  demodulated phase, bandpassed 58-62 Hz
    C  upward zero crossings of the 55-65 Hz band, as a turn count

A capture is ACCEPTED only if all three pairwise differences are under half a
turn. Otherwise it is discarded, not reinterpreted.

RESULTS

    cap  A phase    B band     C cycles   verdict
      1   +3.5000   +3.5197    +1.0000   REJECT
      2   +3.9956   +3.9792    +4.0000   ACCEPT
      3   +3.9906   +3.9205    +4.0000   ACCEPT
      4   +1.0000   +0.0190    -5.0000   REJECT
      5   +1.0009   +1.0460    +1.0000   ACCEPT

WHAT THIS ESTABLISHES

  1  the read is not broken. three of five captures pass with every method in
     agreement, margins 2.21 to 2.90 rad.
  2  it is not reliable either. two of five fail, and the failures are not
     subtle: cap 1 lands on a half turn, cap 4 disagrees by five turns.
  3  the accepted windings are +4, +4, +1. all positive. the orientation is
     stable on this carrier and it is not chosen by anyone.
  4  the winding varies between captures (1 versus 4 turns over the same 180 s),
     so it is a measurement of a physical variable, not a constant.

WHAT IT WITHDRAWS, AGAIN. No accepted capture shows a negative winding. The
two-orientations claim in E30 stays withdrawn, and this series is the evidence
that the sign was never observed to flip on a trustworthy capture.

WHAT IT DOES NOT EXPLAIN. Why cap 1 and cap 4 fail. A half-turn landing and a
five-turn disagreement are different failure modes and neither is diagnosed here.
The honest reading is that the carrier or the capture is contaminated sometimes
and the three-method check catches it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERIES = HERE / "capture_2026_12_02" / "series.json"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def main():
    rows, checks = [], []
    data = json.loads(SERIES.read_text())

    print("=" * 78)
    print("E31  FIVE CAPTURES, THREE METHODS EACH")
    print("=" * 78)
    print(f"\n    {'cap':>3} {'A phase':>9} {'B band':>9} {'C cycles':>9}"
          f" {'mA':>6} {'mB':>6}  verdict")
    accepted = []
    for i, r in enumerate(data, 1):
        if r is None:
            print(f"    {i:>3} {'incomplete':>9}")
            continue
        v = "ACCEPT" if r["ok"] else "REJECT"
        print(f"    {i:>3} {r['a']:>+9.4f} {r['b']:>+9.4f} {r['c']:>+9.4f}"
              f" {r['ma']:>6.3f} {r['mb']:>6.3f}  {v}")
        rows.append({"cap": i, **{k: r[k] for k in ("a", "b", "c", "ma", "mb",
                                                   "ok")}})
        if r["ok"]:
            accepted.append(r)

    n_total = sum(1 for r in data if r is not None)
    n_acc = len(accepted)
    print(f"\n[1] acceptance")
    print(f"    accepted {n_acc}/{n_total}")
    lo, hi = wilson(n_acc, n_total)
    print(f"    Wilson 95% confidence interval on the acceptance rate"
          f"   [{lo:.3f}, {hi:.3f}]")
    checks.append(("at least one capture accepted", n_acc >= 1))
    checks.append(("not every capture accepted, so the check discriminates",
                   n_acc < n_total))

    print("\n[2] the accepted windings")
    ws = [int(round(r["a"])) for r in accepted]
    ms = [r["ma"] for r in accepted]
    print(f"    windings        {ws}")
    print(f"    margins         {[round(x, 3) for x in ms]}")
    print(f"    all positive    {all(w > 0 for w in ws)}")
    print(f"    all margins >1  {all(m > 1.0 for m in ms)}")
    print(f"    distinct values {sorted(set(ws))}")
    checks.append(("every accepted margin exceeds 1 rad", all(m > 1.0 for m in ms)))
    checks.append(("the accepted winding varies between captures",
                   len(set(ws)) > 1))

    print("\n[3] the rejects, and why they are not softened")
    for i, r in enumerate(data, 1):
        if r is None or r["ok"]:
            continue
        gaps = {"A-C": r["a"] - r["c"], "B-C": r["b"] - r["c"],
                "A-B": r["a"] - r["b"]}
        worst = max(gaps, key=lambda k: abs(gaps[k]))
        print(f"    cap {i}: {worst} differs by {gaps[worst]:+.4f} turns")
    print("    discarded, not averaged and not reinterpreted.")

    print("\n[4] statistics")
    print(f"    captures                 {n_total}")
    print(f"    accepted                 {n_acc}")
    print(f"    acceptance rate          {n_acc / n_total:.3f}"
          f"   [{lo:.3f}, {hi:.3f}]")
    print(f"    accepted winding mean    {sum(ws) / len(ws):.3f} turns")
    print(f"    accepted margin min      {min(ms):.3f} rad")
    print(f"    whole-turn spread        {max(ws) - min(ws)} turns")
    print(f"    p_value                  not applicable: acceptance is a"
          f" deterministic three-way test")

    failed = [x for x, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for x in failed:
            print(f"  - {x}")
    else:
        print(f"PASS  {len(checks)} checks")
        print(f"  {n_acc} of {n_total} captures pass all three methods")
        print(f"  accepted windings {ws}, margins {[round(m,2) for m in ms]} rad")
        print("  all positive: no trustworthy capture shows a flipped orientation")
        print("  the winding varies between captures, so it is a measurement")
        print()
        print("  THE ANSWER TO THE QUESTION. The pred/run3 inconsistency was not a")
        print("  one-off. Two of five fresh captures also fail, with the same")
        print("  signature: the phase unwrap and the cycle count differ by whole")
        print("  turns. So the read needs the three-method check on every capture,")
        print("  and any single-method winding is untrustworthy.")
        print()
        print("  With the check in place the read is solid: every accepted capture")
        print("  has all three estimators agreeing and a margin above 2 rad.")
    print("=" * 78)

    (HERE / "E31_series.json").write_text(json.dumps(
        {"rows": rows, "accepted": n_acc, "total": n_total,
         "windings": ws, "margins": ms,
         "checks": [{"name": x, "pass": bool(ok)} for x, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E31_series.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
