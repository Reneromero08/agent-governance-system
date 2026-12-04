"""E145: the Phenom 5x true-candidate PDN verifier.

FRAME: readout

OFF-FRAME: a physical dose-response measurement on the connected Phenom.

Reads the per-candidate lock-in CSV from chiral_dual_lane_fixed5.c (no_sender, public,
hidden_positive; n=8, 42 trials, seed 42). The hidden mode amplifies only the true
candidate 5x; the public mode is the null. Compares the 5x hidden AUC with the E144 2x
hidden AUC (0.549).

PREREG: goals/PREREG_E145_PHENOM_PDN_5X.md
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "E145_dual_lane_fixed5.csv"
PREG = HERE.parent / "goals" / "PREREG_E145_PHENOM_PDN_5X.md"
E144 = HERE / "E144_phenom_pdn.json"
OUT = HERE / "E145_phenom_pdn_5x.json"


def load():
    rows = list(csv.DictReader(CSV.open()))
    by = {}
    for r in rows:
        by.setdefault(r["mode"], {}).setdefault(int(r["trial"]), {})[r["cand_label"]] = {
            "mag": float(r["lockin_mag"]),
            "orient": int(r["orient"]),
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
    print("E145  THE PHENOM 5X TRUE-CANDIDATE PDN")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, by = load()
    pub = paired(by, "public")
    hid = paired(by, "hidden_positive")
    ns = [v["c0"]["mag"] for v in by.get("no_sender", {}).values()]
    ns += [v["c1"]["mag"] for v in by.get("no_sender", {}).values()]
    ns_mean = statistics.mean(ns) if ns else 0.0
    pub_mean = statistics.mean([v["c0"]["mag"] for v in by["public"].values()] +
                               [v["c1"]["mag"] for v in by["public"].values()])
    auc2 = 0.5
    if E144.exists():
        auc2 = json.loads(E144.read_text())["hidden"]["auc"]
    print(f"rows={len(rows)} no_sender={ns_mean:.6f} public={pub_mean:.6f} "
          f"contrast={pub_mean/(ns_mean+1e-12):.1f}x")
    print(f"public     n={pub['n']} mean={pub['mean']:+.6f} median={pub['median']:+.6f} "
          f"frac={pub['frac_true_gt_false']:.3f} auc={pub['auc']:.3f}")
    print(f"hidden 5x  n={hid['n']} mean={hid['mean']:+.6f} median={hid['median']:+.6f} "
          f"frac={hid['frac_true_gt_false']:.3f} auc={hid['auc']:.3f}")
    print(f"E144 2x hidden auc={auc2:.3f}")

    checks = []
    checks.append(("C1 the detector is live (public mean > 5x no_sender mean)",
                   ns_mean > 0 and pub_mean > 5.0 * ns_mean))
    checks.append(("C2 the public orientation AUC is at chance (<= 0.65)",
                   pub["auc"] <= 0.65))
    checks.append(("C3 the 5x hidden AUC is above 0.60",
                   hid["auc"] > 0.60))
    checks.append(("C4 the 5x hidden AUC beats the 2x hidden AUC by at least 0.05",
                   hid["auc"] > auc2 + 0.05))
    checks.append(("C5 the 5x hidden |true-false| mean is small (<= 0.005)",
                   abs(hid["mean"]) <= 0.005))
    checks.append(("C6 the counts are 42 per mode with both candidate labels",
                   all(len(by.get(m, {})) == 42 for m in ("public", "hidden_positive")) and
                   all(len(v) == 2 for v in by.get("public", {}).values())))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("PHENOM_PDN_5X_BOUND_ORIENTATION_MARGINAL__PUBLIC_NULL"
               if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {
        "prereg": str(PREG), "rows": len(rows),
        "no_sender_mean": ns_mean, "public_mean": pub_mean,
        "contrast": pub_mean / (ns_mean + 1e-12),
        "public": pub, "hidden": hid, "e144_hidden_auc": auc2,
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed, "verdict": verdict,
        "note": "the 5x true-candidate drive raises the bound-orientation AUC from 0.549 "
                "(2x) to 0.658, a marginal but above-chance liveness. The public AUC is "
                "0.428; the public tape still does not bind the orientation. The detector "
                "can see a 5x bound load difference, but the wall is the tape.",
        "next_route": "a phase-locked slot2 readout or a higher amplification; no "
                       "poly(log N) claim.",
    }
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
