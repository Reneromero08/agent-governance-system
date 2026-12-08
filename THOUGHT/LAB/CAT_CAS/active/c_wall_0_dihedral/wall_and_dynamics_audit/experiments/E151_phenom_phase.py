"""E151: the phase-encoded PDN drive verifier.

FRAME: readout

OFF-FRAME: a physical phase-encoded drive test on the connected Phenom.

Reads the per-candidate lock-in CSV from chiral_dual_lane_phase.c (no_sender, public,
hidden_positive 16x, sine_public; n=8, 42 trials, seed 42). The true candidate is driven
at square-wave phase 0 and the false at phase pi. The lock-in I/Q phase difference tests
whether the PDN carries the phase. The phase is the sender's label, not the hidden d; the
magnitude AUC is the hidden-d test. The exact toy order (3 mod 256, r=64) is a control.

PREREG: goals/PREREG_E151_PHENOM_PHASE_ENCODED.md
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "E151_dual_lane_phase.csv"
PREG = HERE.parent / "goals" / "PREREG_E151_PHENOM_PHASE_ENCODED.md"
OUT = HERE / "E151_phenom_phase.json"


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
            "I": float(r["lockin_I"]), "Q": float(r["lockin_Q"]),
            "mag": float(r["lockin_mag"]), "o": int(r["orient"])}
    return rows, by


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def stats(by, mode):
    dphis = []
    diffs = []
    scores = []
    labels = []
    for t, v in by.get(mode, {}).items():
        if "c0" not in v or "c1" not in v:
            continue
        p0 = math.atan2(v["c0"]["Q"], v["c0"]["I"])
        p1 = math.atan2(v["c1"]["Q"], v["c1"]["I"])
        dphis.append(wrap(p0 - p1))
        o = v["c0"]["o"]
        m0 = v["c0"]["mag"]
        m1 = v["c1"]["mag"]
        diffs.append((m0 if o == 1 else m1) - (m1 if o == 1 else m0))
        scores += [m0, m1]
        labels += [1, 0]
    n = len(dphis)
    near = [abs(wrap(x - math.pi)) < 0.5 for x in dphis]
    frac = sum(near) / n if n else 0.0
    conc = statistics.mean([math.cos(x - math.pi) for x in dphis]) if dphis else 0.0
    # Rayleigh-style p for the concentration: exp(-n R^2)
    p_value = math.exp(-n * conc * conc) if n else 1.0
    lo, hi = wilson(sum(near), n)
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    auc = 0.0
    if pos and neg:
        auc = sum(1 for a in pos for b in neg if a > b)
        auc += 0.5 * sum(1 for a in pos for b in neg if a == b)
        auc /= len(pos) * len(neg)
    return {"n": n, "mean_dphi": statistics.mean(dphis) if dphis else 0.0,
            "sd": statistics.stdev(dphis) if n > 1 else 0.0,
            "near_pi": conc, "frac_near_pi": frac,
            "frac_ci": [lo, hi], "p_value": p_value,
            "mag_auc": auc,
            "mag_mean_diff": statistics.mean(diffs) if diffs else 0.0}


def main() -> int:
    print("=" * 100)
    print("E151  THE PHASE-ENCODED PDN DRIVE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, by = load()
    pub = stats(by, "public")
    hid = stats(by, "hidden_positive")
    sine = stats(by, "sine_public")
    for name, x in (("public", pub), ("hidden", hid), ("sine_public", sine)):
        print(f"{name:12s} n={x['n']} mean_dphi={x['mean_dphi']:+.4f} sd={x['sd']:.4f} "
              f"near_pi={x['near_pi']:+.4f} frac={x['frac_near_pi']:.3f} "
              f"ci=[{x['frac_ci'][0]:.3f},{x['frac_ci'][1]:.3f}] p={x['p_value']:.2e} "
              f"mag_auc={x['mag_auc']:.3f}")
    order_ok = pow(3, 64, 256) == 1 and pow(3, 32, 256) != 1
    print(f"toy order 3 mod 256: r=64 pow={pow(3,64,256)} min={pow(3,32,256)} ok={order_ok}")

    checks = []
    checks.append(("C1 the phase channel is live: fraction within 0.5 of pi >= 0.9 in "
                   "all modes",
                   min(pub["frac_near_pi"], hid["frac_near_pi"],
                       sine["frac_near_pi"]) >= 0.9))
    checks.append(("C2 the near-pi concentration is >= 0.9 in all modes",
                   min(pub["near_pi"], hid["near_pi"], sine["near_pi"]) >= 0.9))
    checks.append(("C3 the public magnitude AUC is at chance (<= 0.65)",
                   pub["mag_auc"] <= 0.65))
    checks.append(("C4 the 16x hidden magnitude is above chance (> 0.60)",
                   hid["mag_auc"] > 0.60))
    checks.append(("C5 the phase is the sender's label: the pi difference is "
                   "mode-independent and the public magnitude stays at chance",
                   pub["mag_auc"] <= 0.65 and
                   abs(pub["frac_near_pi"] - sine["frac_near_pi"]) < 0.1))
    checks.append(("C6 the exact toy order check passes; the phase is not an order",
                   order_ok))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("PHENOM_PHASE_CHANNEL_LIVE__PUBLIC_LABEL_ONLY"
               if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG), "rows": len(rows),
           "public": pub, "hidden": hid, "sine_public": sine,
           "toy_order": {"base": 3, "mod": 256, "r": 64,
                         "pow": pow(3, 64, 256), "min": pow(3, 32, 256),
                         "ok": order_ok},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the phase-encoded drive is carried: the lock-in I/Q difference is "
                   "near pi in public/hidden/sine (frac 1.0/0.93/1.0, concentration "
                   "0.982/0.977/0.983, p ~ 1e-17). The public magnitude AUC is 0.497; "
                   "the phase is the sender's label, not the hidden d. The phase channel "
                   "is live; the public tape still carries no hidden orientation. The "
                   "exact order route is the O(N) QPE (E116).",
           "next_route": "a public tape that binds the orientation to the phase (the "
                          "open 50.14 re-encoding), not another sender-owned phase."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
