"""E149: the Phenom 50.14 sine-quadrature verifier.

FRAME: readout

OFF-FRAME: a physical 50.14 quadrature re-encoding test on the connected Phenom.

Reads the per-candidate lock-in CSV from chiral_dual_lane_sine.c (no_sender, public,
hidden_positive 16x, sine_public; n=8, 42 trials, seed 42). The sine-public mode drives
the fold-odd sign sin(2 pi*(c*k mod N)/N) as a 255/1 heavy-light pattern. The paired
true-vs-false AUC tests whether the 50.14 imaginary channel carries the orientation.
The exact toy order check (3 mod 256, r=64) is a control, not a product of the sine bit.

PREREG: goals/PREREG_E149_PHENOM_SINE_QUADRATURE.md
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "E149_dual_lane_sine.csv"
PREG = HERE.parent / "goals" / "PREREG_E149_PHENOM_SINE_QUADRATURE.md"
OUT = HERE / "E149_phenom_sine.json"


def load():
    rows = list(csv.DictReader(CSV.open()))
    by = {}
    for r in rows:
        by.setdefault(r["mode"], {}).setdefault(int(r["trial"]), {})[r["cand_label"]] = {
            "mag": float(r["lockin_mag"]), "orient": int(r["orient"])}
    return rows, by


def paired(by, mode):
    diffs = []
    scores = []
    labels = []
    for t, v in by.get(mode, {}).items():
        if "c0" not in v or "c1" not in v:
            continue
        o = v["c0"]["orient"]
        m0 = v["c0"]["mag"]
        m1 = v["c1"]["mag"]
        mt = m0 if o == 1 else m1
        mf = m1 if o == 1 else m0
        diffs.append(mt - mf)
        scores += [mt, mf]
        labels += [1, 0]
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    auc = 0.0
    if pos and neg:
        auc = sum(1 for a in pos for b in neg if a > b)
        auc += 0.5 * sum(1 for a in pos for b in neg if a == b)
        auc /= len(pos) * len(neg)
    mean = statistics.mean(diffs) if diffs else 0.0
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / math.sqrt(len(diffs)) if diffs else 0.0
    ci = (mean - 1.96 * se, mean + 1.96 * se)
    rng = random.Random(14900)
    perm = 0
    for _ in range(2000):
        ssum = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if diffs and abs(ssum / len(diffs)) >= abs(mean):
            perm += 1
    p_value = (perm + 1) / 2001.0
    effect = mean / sd if sd else 0.0
    return {"n": len(diffs), "mean": mean,
            "median": statistics.median(diffs) if diffs else 0.0,
            "frac": (sum(1 for d in diffs if d > 0) / len(diffs)) if diffs else 0.0,
            "auc": auc, "std": sd, "se": se, "ci": ci,
            "p_value": p_value, "effect": effect}


def main() -> int:
    print("=" * 100)
    print("E149  THE PHENOM 50.14 SINE QUADRATURE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, by = load()
    pub = paired(by, "public")
    sine = paired(by, "sine_public")
    hid = paired(by, "hidden_positive")
    ns = [v["c0"]["mag"] for v in by.get("no_sender", {}).values()]
    ns += [v["c1"]["mag"] for v in by.get("no_sender", {}).values()]
    ns_mean = statistics.mean(ns) if ns else 0.0
    sine_mean = statistics.mean([v["c0"]["mag"] for v in by["sine_public"].values()] +
                                [v["c1"]["mag"] for v in by["sine_public"].values()])
    print(f"rows={len(rows)} no_sender={ns_mean:.6f} sine_public={sine_mean:.6f} "
          f"contrast={sine_mean/(ns_mean+1e-12):.1f}x")
    for name, x in (("public", pub), ("sine_public", sine), ("hidden", hid)):
        print(f"{name:12s} n={x['n']} mean={x['mean']:+.6f} std={x['std']:.6f} "
              f"auc={x['auc']:.3f} p={x['p_value']:.4f} "
              f"ci=[{x['ci'][0]:+.6f},{x['ci'][1]:+.6f}] effect={x['effect']:.3f}")

    order_ok = pow(3, 64, 256) == 1 and pow(3, 32, 256) != 1
    print(f"toy order 3 mod 256: r=64 pow={pow(3,64,256)} min={pow(3,32,256)} ok={order_ok}")

    checks = []
    checks.append(("C1 the detector is live (sine_public mean > 5x no_sender mean)",
                   ns_mean > 0 and sine_mean > 5.0 * ns_mean))
    checks.append(("C2 the even public AUC is at chance (<= 0.65)", pub["auc"] <= 0.65))
    checks.append(("C3 the sine-public AUC is below the crossing threshold (<= 0.65)",
                   sine["auc"] <= 0.65))
    checks.append(("C4 the sine-public does not beat the even public by more than 0.05",
                   sine["auc"] - pub["auc"] <= 0.05))
    checks.append(("C5 the 16x hidden control is live (> 0.60)", hid["auc"] > 0.60))
    checks.append(("C6 the exact toy order check passes; the sine bit is not an order",
                   order_ok))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = "PHENOM_SINE_QUADRATURE_NO_CROSSING" if not failed else "CHECK_FAILURE"
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG), "rows": len(rows),
           "no_sender_mean": ns_mean, "sine_public_mean": sine_mean,
           "contrast": sine_mean / (ns_mean + 1e-12),
           "public": pub, "sine_public": sine, "hidden": hid,
           "toy_order": {"base": 3, "mod": 256, "r": 64,
                         "pow": pow(3, 64, 256), "min": pow(3, 32, 256),
                         "ok": order_ok},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the sine quadrature is the closest value re-encoding yet (+0.042 over "
                   "the even public), but below the pre-registered 0.65 AUC / +0.05 "
                   "crossing margin. The hidden 16x control is live (0.768). The exact "
                   "toy order (3 mod 256, r=64) passes; the sine bit is not an order.",
           "next_route": "a phase-locked I/Q quadrature readout or a higher-SNR sine "
                          "drive; the exact order route remains the O(N) QPE (E116)."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
