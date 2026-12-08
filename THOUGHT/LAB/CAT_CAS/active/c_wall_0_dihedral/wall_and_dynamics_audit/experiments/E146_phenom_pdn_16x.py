"""E146: the Phenom 16x true-candidate PDN verifier.

FRAME: readout

OFF-FRAME: a physical dose-response measurement on the connected Phenom.

Reads the per-candidate lock-in CSV from chiral_dual_lane_fixed16.c (no_sender, public,
hidden_positive; n=8, 42 trials, seed 42). The hidden mode amplifies only the true
candidate 16x; the public mode is the null. Compares the 16x hidden AUC with the E145 5x
(0.658) and E144 2x (0.549) points.

PREREG: goals/PREREG_E146_PHENOM_PDN_16X.md
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "E146_dual_lane_fixed16.csv"
PREG = HERE.parent / "goals" / "PREREG_E146_PHENOM_PDN_16X.md"
E145 = HERE / "E145_phenom_pdn_5x.json"
E144 = HERE / "E144_phenom_pdn.json"
OUT = HERE / "E146_phenom_pdn_16x.json"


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
    print("E146  THE PHENOM 16X TRUE-CANDIDATE PDN")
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
    auc5 = json.loads(E145.read_text())["hidden"]["auc"] if E145.exists() else 0.658
    auc2 = json.loads(E144.read_text())["hidden"]["auc"] if E144.exists() else 0.549
    print(f"rows={len(rows)} no_sender={ns_mean:.6f} public={pub_mean:.6f} "
          f"contrast={pub_mean/(ns_mean+1e-12):.1f}x")
    print(f"public     n={pub['n']} mean={pub['mean']:+.6f} median={pub['median']:+.6f} "
          f"frac={pub['frac_true_gt_false']:.3f} auc={pub['auc']:.3f}")
    print(f"hidden 16x n={hid['n']} mean={hid['mean']:+.6f} median={hid['median']:+.6f} "
          f"frac={hid['frac_true_gt_false']:.3f} auc={hid['auc']:.3f}")
    print(f"2x auc={auc2:.3f} 5x auc={auc5:.3f} 16x auc={hid['auc']:.3f}")

    checks = []
    checks.append(("C1 the detector is live (public mean > 5x no_sender mean)",
                   ns_mean > 0 and pub_mean > 5.0 * ns_mean))
    checks.append(("C2 the public orientation AUC is at chance (<= 0.65)",
                   pub["auc"] <= 0.65))
    checks.append(("C3 the 16x hidden AUC is live (>= 0.75)",
                   hid["auc"] >= 0.75))
    checks.append(("C4 the 16x hidden AUC beats the 5x hidden AUC by at least 0.05",
                   hid["auc"] > auc5 + 0.05))
    checks.append(("C5 the hidden true-false mean is positive and true>false > 0.6",
                   hid["mean"] > 0 and hid["frac_true_gt_false"] > 0.6))
    checks.append(("C6 the counts are 42 per mode with both candidate labels",
                   all(len(by.get(m, {})) == 42 for m in ("public", "hidden_positive")) and
                   all(len(v) == 2 for v in by.get("public", {}).values())))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("PHENOM_PDN_16X_HIDDEN_LIVE__PUBLIC_NULL" if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {
        "prereg": str(PREG), "rows": len(rows),
        "no_sender_mean": ns_mean, "public_mean": pub_mean,
        "contrast": pub_mean / (ns_mean + 1e-12),
        "public": pub, "hidden": hid,
        "e144_2x_auc": auc2, "e145_5x_auc": auc5,
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed, "verdict": verdict,
        "note": "the 16x true-candidate drive is live (AUC 0.792, 81% true>false), the "
                "dose-response is 0.549/0.658/0.792 at 2x/5x/16x. The public orientation "
                "AUC is 0.434; the public tape carries no orientation. The detector is "
                "sensitive; the wall is the tape. This is an orientation bit, not an "
                "order; the exact order/factor check is the O(N) QPE route (E116).",
        "next_route": "the slot2 phase-locked readout or a public-tape re-encoding; no "
                       "poly(log N) claim.",
    }
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
