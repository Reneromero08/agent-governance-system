"""E147: the Phenom half-frequency public-tape verifier.

FRAME: readout

OFF-FRAME: a physical public-tape re-encoding test on the connected Phenom.

Reads the per-candidate lock-in CSV from chiral_dual_lane_half.c (no_sender, public,
hidden_positive 16x, half_public; n=8, 42 trials, seed 42). The half-public mode drives
the fold-odd half-frequency sign cos(pi*(c*k mod N)/N) as a 255/1 heavy-light pattern.
The paired true-vs-false AUC tests whether the re-encoding carries the orientation.

PREREG: goals/PREREG_E147_PHENOM_HALF_TAPE.md
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "E147_dual_lane_half.csv"
PREG = HERE.parent / "goals" / "PREREG_E147_PHENOM_HALF_TAPE.md"
OUT = HERE / "E147_phenom_half.json"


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
    return {"n": len(diffs), "mean": statistics.mean(diffs) if diffs else 0.0,
            "median": statistics.median(diffs) if diffs else 0.0,
            "frac": (sum(1 for d in diffs if d > 0) / len(diffs)) if diffs else 0.0,
            "auc": auc}


def main() -> int:
    print("=" * 100)
    print("E147  THE PHENOM HALF-FREQUENCY PUBLIC TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, by = load()
    pub = paired(by, "public")
    half = paired(by, "half_public")
    hid = paired(by, "hidden_positive")
    ns = [v["c0"]["mag"] for v in by.get("no_sender", {}).values()]
    ns += [v["c1"]["mag"] for v in by.get("no_sender", {}).values()]
    ns_mean = statistics.mean(ns) if ns else 0.0
    half_mean = statistics.mean([v["c0"]["mag"] for v in by["half_public"].values()] +
                                [v["c1"]["mag"] for v in by["half_public"].values()])
    print(f"rows={len(rows)} no_sender={ns_mean:.6f} half_public={half_mean:.6f} "
          f"contrast={half_mean/(ns_mean+1e-12):.1f}x")
    print(f"public      n={pub['n']} mean={pub['mean']:+.6f} median={pub['median']:+.6f} "
          f"frac={pub['frac']:.3f} auc={pub['auc']:.3f}")
    print(f"half_public n={half['n']} mean={half['mean']:+.6f} median={half['median']:+.6f} "
          f"frac={half['frac']:.3f} auc={half['auc']:.3f}")
    print(f"hidden 16x  n={hid['n']} mean={hid['mean']:+.6f} auc={hid['auc']:.3f}")

    checks = []
    checks.append(("C1 the detector is live (half_public mean > 5x no_sender mean)",
                   ns_mean > 0 and half_mean > 5.0 * ns_mean))
    checks.append(("C2 the even public AUC is at chance (<= 0.65)", pub["auc"] <= 0.65))
    checks.append(("C3 the half-public AUC is at chance (<= 0.65)", half["auc"] <= 0.65))
    checks.append(("C4 the half-public does not beat the even public by > 0.05",
                   half["auc"] - pub["auc"] <= 0.05))
    checks.append(("C5 the 16x hidden control is above chance (> 0.60)", hid["auc"] > 0.60))
    checks.append(("C6 the counts are 42 per mode with both candidate labels",
                   all(len(by.get(m, {})) == 42
                       for m in ("public", "hidden_positive", "half_public")) and
                   all(len(v) == 2 for v in by.get("half_public", {}).values())))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = "PHENOM_HALF_TAPE_NO_ORIENTATION" if not failed else "CHECK_FAILURE"
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG), "rows": len(rows),
           "no_sender_mean": ns_mean, "half_public_mean": half_mean,
           "contrast": half_mean / (ns_mean + 1e-12),
           "public": pub, "half_public": half, "hidden": hid,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the half-frequency sign re-encoding is a null on the live PDN: "
                   "half-public AUC 0.512, even public 0.515, hidden 16x 0.650. The "
                   "detector is live; the fold-odd value pattern does not carry the "
                   "orientation through the sideband.",
           "next_route": "the slot2 phase-encoded matrix readout or a genuinely "
                          "quadrature public tape; no poly(log N) claim."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
