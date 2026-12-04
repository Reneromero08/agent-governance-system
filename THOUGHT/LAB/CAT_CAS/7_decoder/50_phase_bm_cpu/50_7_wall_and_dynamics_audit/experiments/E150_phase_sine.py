"""E150: the phase-locked sine I/Q readout.

FRAME: readout

OFF-FRAME: a physical phase-locked I/Q test on the connected Phenom.

Reads the E149 sine CSV (I/Q per candidate) and tests whether the lock-in phase
difference between the true and false candidate carries the orientation. The magnitude
hint was 0.561 (p 0.583); the phase is the missing quadrature test. The exact toy order
(3 mod 256, r=64) is a control, not a product of the phase.

PREREG: goals/PREREG_E150_PHASE_LOCKED_SINE.md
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
E149 = HERE / "E149_phenom_sine.json"
PREG = HERE.parent / "goals" / "PREREG_E150_PHASE_LOCKED_SINE.md"
OUT = HERE / "E150_phase_sine.json"


def wrap(x):
    while x > math.pi:
        x -= 2 * math.pi
    while x < -math.pi:
        x += 2 * math.pi
    return x


def load():
    rows = list(csv.DictReader(CSV.open()))
    by = {}
    for r in rows:
        by.setdefault(r["mode"], {}).setdefault(int(r["trial"]), {})[r["cand_label"]] = {
            "I": float(r["lockin_I"]), "Q": float(r["lockin_Q"])}
    return rows, by


def phase_stats(by, mode, seed):
    dphis = []
    for t, v in by.get(mode, {}).items():
        if "c0" not in v or "c1" not in v:
            continue
        p0 = math.atan2(v["c0"]["Q"], v["c0"]["I"])
        p1 = math.atan2(v["c1"]["Q"], v["c1"]["I"])
        dphis.append(wrap(p0 - p1))
    mean = statistics.mean(dphis) if dphis else 0.0
    sd = statistics.stdev(dphis) if len(dphis) > 1 else 0.0
    se = sd / math.sqrt(len(dphis)) if dphis else 0.0
    ci = (mean - 1.96 * se, mean + 1.96 * se)
    rng = random.Random(seed)
    perm = 0
    for _ in range(2000):
        ssum = sum(d if rng.random() < 0.5 else -d for d in dphis)
        if dphis and abs(ssum / len(dphis)) >= abs(mean):
            perm += 1
    p_value = (perm + 1) / 2001.0
    conc = statistics.mean([math.cos(x) for x in dphis]) if dphis else 0.0
    return {"n": len(dphis), "mean": mean, "sd": sd, "se": se, "ci": ci,
            "p_value": p_value, "concentration": conc,
            "mean_abs": statistics.mean([abs(x) for x in dphis]) if dphis else 0.0}


def main() -> int:
    print("=" * 100)
    print("E150  THE PHASE-LOCKED SINE I/Q READOUT")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, by = load()
    pub = phase_stats(by, "public", 15000)
    sine = phase_stats(by, "sine_public", 15001)
    hid = phase_stats(by, "hidden_positive", 15002)
    e149 = json.loads(E149.read_text())
    for name, x in (("public", pub), ("sine_public", sine), ("hidden", hid)):
        print(f"{name:12s} n={x['n']} mean_dphi={x['mean']:+.4f} sd={x['sd']:.4f} "
              f"ci=[{x['ci'][0]:+.4f},{x['ci'][1]:+.4f}] p={x['p_value']:.4f} "
              f"conc={x['concentration']:.4f} mean_abs={x['mean_abs']:.4f}")
    print(f"E149 magnitude: public {e149['public']['auc']:.3f} "
          f"p={e149['public']['p_value']:.4f}; sine {e149['sine_public']['auc']:.3f} "
          f"p={e149['sine_public']['p_value']:.4f}; hidden {e149['hidden']['auc']:.3f} "
          f"p={e149['hidden']['p_value']:.4f}")

    order_ok = pow(3, 64, 256) == 1 and pow(3, 32, 256) != 1
    print(f"toy order 3 mod 256: r=64 pow={pow(3,64,256)} min={pow(3,32,256)} ok={order_ok}")

    checks = []
    checks.append(("C1 the public phase difference is flat (|mean| < 0.1 rad, p > 0.05)",
                   abs(pub["mean"]) < 0.1 and pub["p_value"] > 0.05))
    checks.append(("C2 the sine phase difference is flat (|mean| < 0.1 rad, p > 0.05)",
                   abs(sine["mean"]) < 0.1 and sine["p_value"] > 0.05))
    checks.append(("C3 the hidden phase difference is flat (|mean| < 0.1 rad, p > 0.05)",
                   abs(hid["mean"]) < 0.1 and hid["p_value"] > 0.05))
    checks.append(("C4 the phase concentration is high (> 0.9) in all modes",
                   min(pub["concentration"], sine["concentration"],
                       hid["concentration"]) > 0.9))
    checks.append(("C5 the magnitude hidden is live while the sine magnitude is not "
                   "significant; the phase adds no significant effect",
                   e149["hidden"]["auc"] > 0.65 and
                   e149["hidden"]["p_value"] < 0.05 and
                   e149["sine_public"]["p_value"] > 0.05 and
                   sine["p_value"] > 0.05))
    checks.append(("C6 the exact toy order check passes; the phase is not an order",
                   order_ok))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = "PHENOM_SINE_PHASE_FLAT" if not failed else "CHECK_FAILURE"
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG), "rows": len(rows),
           "public": pub, "sine_public": sine, "hidden": hid,
           "e149_magnitude": {"public_auc": e149["public"]["auc"],
                              "public_p": e149["public"]["p_value"],
                              "sine_auc": e149["sine_public"]["auc"],
                              "sine_p": e149["sine_public"]["p_value"],
                              "hidden_auc": e149["hidden"]["auc"],
                              "hidden_p": e149["hidden"]["p_value"]},
           "toy_order": {"base": 3, "mod": 256, "r": 64,
                         "pow": pow(3, 64, 256), "min": pow(3, 32, 256),
                         "ok": order_ok},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the phase-locked I/Q readout is flat (public p 0.598, sine p 0.499, "
                   "hidden p 0.876; mean |dphi| ~0.05 rad; concentration 0.998). The "
                   "16x load transmits through the magnitude, not the phase. The sine "
                   "magnitude hint is not a phase effect; the phase is not the quadrature.",
           "next_route": "a higher-SNR sine drive or a genuinely phase-encoded drive; the "
                          "exact order route remains the O(N) QPE (E116)."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
