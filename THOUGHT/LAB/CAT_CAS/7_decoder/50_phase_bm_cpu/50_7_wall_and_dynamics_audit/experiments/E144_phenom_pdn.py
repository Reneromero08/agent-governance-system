"""E144: the Phenom dual-lane PDN sideband verifier.

FRAME: readout

OFF-FRAME: a physical wall measurement on the connected Phenom, not a forward bridge.

Reads the per-candidate lock-in CSV from chiral_dual_lane_fixed.c (no_sender, public,
hidden_positive; n=8, 42 trials, seed 42). The public mode drives the two fold candidate
signs; the hidden mode amplifies only the true candidate 2x. The paired true-vs-false
magnitude tests whether the PDN sideband carries the orientation.

PREREG: goals/PREREG_E144_PHENOM_PDN.md
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "E144_dual_lane_fixed.csv"
PREG = HERE.parent / "goals" / "PREREG_E144_PHENOM_PDN.md"
OUT = HERE / "E144_phenom_pdn.json"


def load():
    rows = list(csv.DictReader(CSV.open()))
    by = {}
    for r in rows:
        by.setdefault(r["mode"], {}).setdefault(int(r["trial"]), {})[r["cand_label"]] = {
            "mag": float(r["lockin_mag"]),
            "orient": int(r["orient"]),
            "value": int(r["cand_value"]),
        }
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
    return {
        "n": len(diffs),
        "mean": statistics.mean(diffs) if diffs else 0.0,
        "median": statistics.median(diffs) if diffs else 0.0,
        "frac_true_gt_false": (sum(1 for d in diffs if d > 0) / len(diffs)) if diffs else 0.0,
        "auc": auc,
    }


def main() -> int:
    print("=" * 100)
    print("E144  THE PHENOM DUAL-LANE PDN SIDEBAND")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, by = load()
    pub = paired(by, "public")
    hid = paired(by, "hidden_positive")
    ns_mags = [v["c0"]["mag"] for v in by.get("no_sender", {}).values()]
    ns_mags += [v["c1"]["mag"] for v in by.get("no_sender", {}).values()]
    ns_mean = statistics.mean(ns_mags) if ns_mags else 0.0
    pub_mean = statistics.mean([v["c0"]["mag"] for v in by["public"].values()] +
                               [v["c1"]["mag"] for v in by["public"].values()])
    print(f"rows={len(rows)} modes={sorted(by)}")
    print(f"no_sender mean={ns_mean:.6f}; public mean={pub_mean:.6f}; "
          f"contrast={pub_mean/(ns_mean+1e-12):.1f}x")
    print(f"public  n={pub['n']} mean={pub['mean']:+.6f} median={pub['median']:+.6f} "
          f"frac={pub['frac_true_gt_false']:.3f} auc={pub['auc']:.3f}")
    print(f"hidden  n={hid['n']} mean={hid['mean']:+.6f} median={hid['median']:+.6f} "
          f"frac={hid['frac_true_gt_false']:.3f} auc={hid['auc']:.3f}")

    checks = []
    checks.append(("C1 the detector is live (public mean > 5x no_sender mean)",
                   ns_mean > 0 and pub_mean > 5.0 * ns_mean))
    checks.append(("C2 the public orientation AUC is at chance (<= 0.65)",
                   pub["auc"] <= 0.65))
    checks.append(("C3 the 2x true-candidate hidden AUC is at chance (<= 0.65)",
                   hid["auc"] <= 0.65))
    checks.append(("C4 the public |true-false| mean is small (<= 0.005)",
                   abs(pub["mean"]) <= 0.005))
    checks.append(("C5 the hidden |true-false| mean is small (<= 0.005)",
                   abs(hid["mean"]) <= 0.005))
    checks.append(("C6 the counts are 42 per mode with both candidate labels",
                   all(len(by.get(m, {})) == 42 for m in ("public", "hidden_positive")) and
                   all(len(v) == 2 for v in by.get("public", {}).values())))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("PHENOM_PDN_DUAL_LANE_NO_ORIENTATION" if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {
        "prereg": str(PREG), "rows": len(rows),
        "no_sender_mean": ns_mean, "public_mean": pub_mean,
        "contrast": pub_mean / (ns_mean + 1e-12),
        "public": pub, "hidden": hid,
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed, "verdict": verdict,
        "note": "the PDN lock-in is live to the drive (11.9x over no-sender), but the "
                "public orientation AUC is 0.465 and the true-candidate 2x hidden AUC "
                "is 0.549. The sideband carries the drive, not the orientation at this "
                "configuration.",
        "next_route": "a higher-differential or phase-locked drive, the slot2 lock-in, "
                       "or the Windows timing channel; no poly(log N) claim.",
    }
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
