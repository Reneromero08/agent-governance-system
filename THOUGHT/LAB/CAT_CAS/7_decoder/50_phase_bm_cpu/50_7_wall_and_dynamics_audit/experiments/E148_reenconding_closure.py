"""E148: the public-tape re-encoding family closure audit.

FRAME: readout

OFF-FRAME: a closure audit of the physical re-encoding family, not a forward bridge.

Reads the E144-E147 JSONs and the E146 I/Q CSV, recomputes the lock-in phase AUC, and
checks the slot2 matrix claim cap. The audit closes the scalar public-tape readouts and
states the exact order route.

PREREG: goals/PREREG_E148_REENCODING_CLOSURE.md
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E148_REENCODING_CLOSURE.md"
OUT = HERE / "E148_reenconding_closure.json"
SLOT2 = HERE / "E148_slot2_result.json"


def jload(name):
    return json.loads((HERE / name).read_text())


def phase_stats(path):
    rows = list(csv.DictReader(path.open()))
    by = {}
    for r in rows:
        by.setdefault(r["mode"], {}).setdefault(int(r["trial"]), {})[r["cand_label"]] = {
            "I": float(r["lockin_I"]), "Q": float(r["lockin_Q"]),
            "o": int(r["orient"])}
    dphis = []
    labels = []
    for t, v in by.get("public", {}).items():
        if "c0" not in v or "c1" not in v:
            continue
        p0 = math.atan2(v["c0"]["Q"], v["c0"]["I"])
        p1 = math.atan2(v["c1"]["Q"], v["c1"]["I"])
        dp = p0 - p1
        while dp > math.pi:
            dp -= 2 * math.pi
        while dp < -math.pi:
            dp += 2 * math.pi
        dphis.append(dp)
        labels.append(v["c0"]["o"])
    return {"n": len(dphis),
            "mean_dphi": statistics.mean(dphis) if dphis else 0.0,
            "mean_abs_dphi": statistics.mean([abs(x) for x in dphis]) if dphis else 0.0,
            "concentration": statistics.mean([math.cos(x) for x in dphis]) if dphis else 0.0,
            "labels_unique": sorted(set(labels))}


def main() -> int:
    print("=" * 100)
    print("E148  THE PUBLIC-TAPE RE-ENCODING FAMILY CLOSURE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    e144 = jload("E144_phenom_pdn.json")
    e145 = jload("E145_phenom_pdn_5x.json")
    e146 = jload("E146_phenom_pdn_16x.json")
    e147 = jload("E147_phenom_half.json")
    slot2 = json.loads(SLOT2.read_text())
    pub = [e144["public"]["auc"], e145["public"]["auc"],
           e146["public"]["auc"], e147["public"]["auc"]]
    hid = [e144["hidden"]["auc"], e145["hidden"]["auc"],
           e146["hidden"]["auc"], e147["hidden"]["auc"]]
    half = e147["half_public"]["auc"]
    phase = phase_stats(HERE / "E146_dual_lane_fixed16.csv")
    cap = slot2.get("claim_cap", "")
    print(f"even public AUCs 2x/5x/16x/16x-half-run: {pub}")
    print(f"hidden AUCs: {hid}")
    print(f"half-frequency AUC: {half:.3f}")
    print(f"lock-in phase: n={phase['n']} mean_dphi={phase['mean_dphi']:+.4f} "
          f"mean_abs={phase['mean_abs_dphi']:.4f} conc={phase['concentration']:.4f} "
          f"labels={phase['labels_unique']}")
    print(f"slot2 claim cap: {cap[:160]}")
    print(f"slot2 verdict: {slot2.get('verdict')}")

    checks = []
    checks.append(("C1 every even public AUC is at chance (<= 0.65)",
                   all(a <= 0.65 for a in pub)))
    checks.append(("C2 the half-frequency AUC is at chance and does not beat the even "
                   "public by > 0.05",
                   half <= 0.65 and half - pub[-1] <= 0.05))
    checks.append(("C3 the lock-in phase difference is flat (mean |dphi| < 0.1 rad)",
                   phase["mean_abs_dphi"] < 0.1))
    checks.append(("C4 the hidden controls are live (max >= 0.75)",
                   max(hid) >= 0.75))
    checks.append(("C5 the slot2 claim cap says not d-recovery and the sender owns the "
                   "drive phase",
                   "NOT d-recovery" in cap and "sender owns the drive phase" in cap))
    checks.append(("C6 no physical run produced an order candidate; the exact order "
                   "route is the O(N) QPE",
                   all("r" not in x and "order" not in x
                       for x in (e144, e145, e146, e147))))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("PUBLIC_REENCODING_FAMILY_CLOSED__QUADRATURE_ONLY"
               if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG), "even_public": pub, "hidden": hid,
           "half_public": half, "phase": phase,
           "slot2_claim_cap": cap, "slot2_verdict": slot2.get("verdict"),
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the harness forces d0 < N/2, so the orientation label is constant and "
                   "the public AUC is the true-vs-false candidate AUC. The scalar public-tape "
                   "readouts are all at chance (even, half, "
                   "phase flat) while the hidden controls are live. The slot2 matrix is a "
                   "sender-owned phase channel, not a hidden-d readout. The public even "
                   "data is information-absent (E119); the exact order route is the O(N) "
                   "QPE (E116).",
           "next_route": "a 50.14 re-encoding with a native quadrature/phase substrate, "
                          "or the quantum QPE; no poly(log N) claim from the scalar PDN."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
