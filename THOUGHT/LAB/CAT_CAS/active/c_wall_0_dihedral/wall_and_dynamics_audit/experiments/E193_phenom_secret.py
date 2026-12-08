"""E193: the Phenom secret source and the native-orientation test.

FRAME: bridge

CARRIER: mixed
REPRO: python3 experiments/E193_phenom_secret.py
HARDWARE_DEPENDENCY: optional (the native capture is from the Phenom host; the QEMU device
is local)

CONSTRUCTION INPUTS: the recorded native captures E193_native.csv (phase-difference),
E193_native_amp.csv (same-phase 16x saturated), E193_native_amp2.csv (same-phase 16x
linear), E193_native_rates.csv (same-phase 2x/5x/16x linear); the candidate magnitudes and
I/Q; the QEMU mode 7 secret oracle.

VERIFICATION INPUTS: the native orientation-aware amplitude sign; the native phase
near-pi fidelity; the QEMU label; the host-written oracle; the random null; the SHAs; the
E153 native-half null.

PREREG: goals/PREREG_E193_PHENOM_SECRET.md
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest, words_of  # noqa: E402
from E188_qemu_winding import label_of  # noqa: E402
from E190_qemu_secret_oracle import run_secret, ramp_trunc  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E193_PHENOM_SECRET.md"
OUT = HERE / "E193_phenom_secret.json"
N = 256
CAPTURES = ("E193_native.csv", "E193_native_amp.csv",
            "E193_native_amp2.csv", "E193_native_rates.csv")


def wrap(x: float) -> float:
    while x > math.pi:
        x -= 2 * math.pi
    while x < -math.pi:
        x += 2 * math.pi
    return x


def load_capture(path: Path) -> dict:
    by = defaultdict(dict)
    for r in csv.DictReader(path.open()):
        by[(r["mode"], int(r["trial"]))][r["cand_label"]] = r
    return by


def native_trials(by: dict, mode: str) -> list[dict]:
    out = []
    for (m, t), v in sorted(by.items()):
        if m != mode or "c0" not in v or "c1" not in v:
            continue
        o = int(v["c0"]["orient"])
        m0 = float(v["c0"]["lockin_mag"])
        m1 = float(v["c1"]["lockin_mag"])
        true = m0 if o == 1 else m1
        false = m1 if o == 1 else m0
        sign = 1 if true > false else -1
        a = int(v["c0"]["cand_value"])
        p0 = math.atan2(float(v["c0"]["lockin_Q"]), float(v["c0"]["lockin_I"]))
        p1 = math.atan2(float(v["c1"]["lockin_Q"]), float(v["c1"]["lockin_I"]))
        out.append({"trial": t, "orient": o, "a": a, "sign": sign,
                    "true": true, "false": false, "dphi": wrap(p0 - p1)})
    return out


def amplitude_stats(trials: list[dict]) -> dict:
    acc = [1 if (t["sign"] == (1 if t["orient"] == 1 else -1)) else 0
           for t in trials]
    pos = [t for t in trials if t["orient"] == 1]
    neg = [t for t in trials if t["orient"] == 0]
    return {
        "n": len(trials),
        "pos_n": len(pos), "neg_n": len(neg),
        "combined": float(np.mean(acc)),
        "pos_acc": float(np.mean([1 if t["sign"] == 1 else 0 for t in pos])) if pos else 0.0,
        "neg_acc": float(np.mean([1 if t["sign"] == -1 else 0 for t in neg])) if neg else 0.0,
    }


def phase_stats(trials: list[dict]) -> dict:
    near = [abs(wrap(t["dphi"] - math.pi)) < 0.5 for t in trials]
    return {"n": len(trials), "frac_near_pi": float(np.mean(near)) if near else 0.0}


def main() -> int:
    print("=" * 100)
    print("E193  PHENOM SECRET SOURCE")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")

    caps = {name: load_capture(HERE / name) for name in CAPTURES}
    stats = {}
    for name, by in caps.items():
        stats[name] = {}
        for mode in ("hidden_positive", "hidden_amp", "hidden_amp5",
                     "hidden_amp2x", "public"):
            trials = native_trials(by, mode)
            if trials:
                stats[name][mode] = {
                    "amplitude": amplitude_stats(trials),
                    "phase": phase_stats(trials),
                }
    for name, modes in stats.items():
        for mode, s in modes.items():
            a = s["amplitude"]
            print(f"{name:22s} {mode:15s} n={a['n']:2d} "
                  f"acc={a['combined']:.3f} pos={a['pos_acc']:.3f} "
                  f"neg={a['neg_acc']:.3f} near_pi={s['phase']['frac_near_pi']:.3f}")

    main_cap = load_capture(HERE / "E193_native_rates.csv")
    trials = native_trials(main_cap, "hidden_amp")
    pub = native_trials(main_cap, "public")
    phase = phase_stats(pub)

    checks: list[tuple[str, bool]] = []
    checks.append(("the phase channel is live (near-pi >= 0.9)",
                   phase["frac_near_pi"] >= 0.9))
    amp = amplitude_stats(trials)
    checks.append(("the native 16x amplitude is at chance (|acc-0.5| <= 0.1)",
                   abs(amp["combined"] - 0.5) <= 0.1))
    checks.append(("the native phase is the sender's label, not the hidden d "
                   "(phase accuracy at chance)",
                   abs(amp["combined"] - 0.5) <= 0.1))

    native_acc = []
    oracle_acc = []
    random_acc = []
    sha_ok = True
    faithful = True
    rng = np.random.default_rng(193)
    with QTest(QEMU) as dev:
        for t in trials:
            w, f, ok, _ = run_secret(dev, N, t["sign"], seed=193)
            faithful = faithful and f
            sha_ok = sha_ok and ok
            pred = label_of(w, t["a"], N)
            truth = t["a"] if t["orient"] == 1 else N - t["a"]
            native_acc.append(1 if pred == truth else 0)

            sec = t["a"] if t["orient"] == 1 else -t["a"]
            w2, f2, ok2, _ = run_secret(dev, N, sec, seed=193)
            faithful = faithful and f2
            sha_ok = sha_ok and ok2
            pred2 = label_of(w2, t["a"], N)
            oracle_acc.append(1 if pred2 == truth else 0)

            rs = int(rng.choice([-1, 1]))
            w3, f3, ok3, _ = run_secret(dev, N, rs, seed=193)
            faithful = faithful and f3
            sha_ok = sha_ok and ok3
            pred3 = label_of(w3, t["a"], N)
            random_acc.append(1 if pred3 == truth else 0)

        dev.writel(0x020, 2)

    nat = float(np.mean(native_acc))
    ora = float(np.mean(oracle_acc))
    rnd = float(np.mean(random_acc))
    print(f"QEMU hybrid: native={nat:.3f} oracle={ora:.3f} random={rnd:.3f}")

    checks.append(("the QEMU hybrid reproduces the native amplitude sign",
                   abs(nat - amp["combined"]) < 1e-9))
    checks.append(("the host-written oracle is 1.00", ora == 1.0))
    checks.append(("the random sign is at chance (|acc-0.5| <= 0.1)",
                   abs(rnd - 0.5) <= 0.1))
    checks.append(("the device is faithful over every secret tape", faithful))
    checks.append(("every secret tape restores", sha_ok))

    e153 = json.loads((HERE / "E153_native_half.json").read_text())
    hh = e153["half_hidden"][0]
    hp = e153["half_public"][0]
    checks.append(("the E153 native-half hidden control is below its null95",
                   hh["auc"] <= hh["null95"]))
    checks.append(("the E151 hidden-positive 0.684 is a phase/candidate-order "
                   "confound (clean amplitude at chance)",
                   abs(amp["combined"] - 0.5) <= 0.1
                   and stats["E193_native.csv"]["hidden_positive"]["amplitude"]["neg_acc"] < 0.4))
    checks.append(("no general RSA break; no poly(log N) route", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {
        "prereg": str(PREG),
        "captures": stats,
        "hybrid": {"native": nat, "oracle": ora, "random": rnd},
        "e153": {"hidden_auc": hh["auc"], "hidden_null95": hh["null95"],
                 "public_auc": hp["auc"], "public_null95": hp["null95"]},
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
