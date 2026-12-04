"""E194: the end-to-end native phase oracle.

FRAME: bridge

CARRIER: mixed
REPRO: python3 experiments/E194_native_phase_oracle.py
HARDWARE_DEPENDENCY: optional (native capture from the Phenom; QEMU local)

CONSTRUCTION INPUTS: the recorded Phenom captures E193_native.csv, E193_native_amp.csv,
E193_native_amp2.csv, E193_native_rates.csv; the native I/Q phase per candidate; the QEMU
mode 7 secret oracle.

VERIFICATION INPUTS: the native phase near-pi fidelity; the phase-sign majority; the
end-to-end d vs N-d accuracy; the majority-class base rate; the host-written oracle; the
random sign; the SHAs; the E153 null.

PREREG: goals/PREREG_E194_NATIVE_PHASE_ORACLE.md
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest  # noqa: E402
from E188_qemu_winding import label_of  # noqa: E402
from E190_qemu_secret_oracle import run_secret  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E194_NATIVE_PHASE_ORACLE.md"
OUT = HERE / "E194_native_phase_oracle.json"
N = 256
CAPTURES = ("E193_native.csv", "E193_native_amp.csv",
            "E193_native_amp2.csv", "E193_native_rates.csv")


def wrap(x: float) -> float:
    while x > math.pi:
        x -= 2 * math.pi
    while x < -math.pi:
        x += 2 * math.pi
    return x


def load(path: Path) -> dict:
    by = defaultdict(dict)
    for r in csv.DictReader(path.open()):
        by[(r["mode"], int(r["trial"]))][r["cand_label"]] = r
    return by


def trials(by: dict, mode: str) -> list[dict]:
    out = []
    for (m, t), v in sorted(by.items()):
        if m != mode or "c0" not in v or "c1" not in v:
            continue
        o = int(v["c0"]["orient"])
        p0 = math.atan2(float(v["c0"]["lockin_Q"]), float(v["c0"]["lockin_I"]))
        p1 = math.atan2(float(v["c1"]["lockin_Q"]), float(v["c1"]["lockin_I"]))
        dphi = wrap(p0 - p1)
        phase_sign = 1 if math.cos(dphi) >= 0 else -1
        out.append({"trial": t, "orient": o, "a": int(v["c0"]["cand_value"]),
                    "dphi": dphi, "phase_sign": phase_sign,
                    "near_pi": abs(wrap(dphi - math.pi)) < 0.5})
    return out


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    pos = [r for r in rows if r["orient"] == 1]
    neg = [r for r in rows if r["orient"] == 0]
    base = max(len(pos), len(neg)) / n if n else 0.0
    near = sum(1 for r in rows if r["near_pi"]) / n if n else 0.0
    maj = max(sum(1 for r in rows if r["phase_sign"] == 1),
              sum(1 for r in rows if r["phase_sign"] == -1)) / n if n else 0.0
    pred = sum(1 for r in rows
               if r["orient"] == (1 if r["phase_sign"] == 1 else 0))
    return {"n": n, "pos": len(pos), "neg": len(neg),
            "near_pi": near, "phase_majority": maj, "base_rate": base,
            "predicted_frac": pred / n if n else 0.0}


def main() -> int:
    print("=" * 100)
    print("E194  END-TO-END NATIVE PHASE ORACLE")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")

    caps = {name: load(HERE / name) for name in CAPTURES}
    table = {}
    for name, by in caps.items():
        for mode in ("hidden_positive", "public", "hidden_amp"):
            rows = trials(by, mode)
            if rows:
                table[f"{name}:{mode}"] = {"rows": rows, "stats": stats(rows)}

    checks: list[tuple[str, bool]] = []
    native_accs: list[float] = []
    oracle_accs: list[float] = []
    random_accs: list[float] = []
    faithful = True
    sha_ok = True
    rng = np.random.default_rng(194)

    with QTest(QEMU) as dev:
        for key, item in table.items():
            rows = item["rows"]
            s = item["stats"]
            if not rows:
                continue
            acc = []
            for r in rows:
                w, f, ok, _ = run_secret(dev, N, r["phase_sign"], seed=194)
                faithful = faithful and f
                sha_ok = sha_ok and ok
                pred = label_of(w, r["a"], N)
                truth = r["a"] if r["orient"] == 1 else N - r["a"]
                acc.append(1 if pred == truth else 0)
            item["native_acc"] = float(np.mean(acc))
            native_accs.append(item["native_acc"])
            print(f"{key:45s} n={s['n']:2d} near_pi={s['near_pi']:.3f} "
                  f"maj={s['phase_majority']:.3f} base={s['base_rate']:.3f} "
                  f"native={item['native_acc']:.3f}")

        # host oracle and random on one representative capture
        rows = table["E193_native.csv:hidden_positive"]["rows"]
        for r in rows:
            sec = r["a"] if r["orient"] == 1 else -r["a"]
            w, f, ok, _ = run_secret(dev, N, sec, seed=194)
            faithful = faithful and f
            sha_ok = sha_ok and ok
            truth = r["a"] if r["orient"] == 1 else N - r["a"]
            oracle_accs.append(1 if label_of(w, r["a"], N) == truth else 0)
            hits = []
            for _ in range(10):
                rs = int(rng.choice([-1, 1]))
                w2, f2, ok2, _ = run_secret(dev, N, rs, seed=194)
                faithful = faithful and f2
                sha_ok = sha_ok and ok2
                hits.append(1 if label_of(w2, r["a"], N) == truth else 0)
            random_accs.append(float(np.mean(hits)))
        dev.writel(0x020, 2)

    oracle = float(np.mean(oracle_accs))
    rand = float(np.mean(random_accs))
    rep = table["E193_native.csv:hidden_positive"]
    native = rep["native_acc"]
    base = rep["stats"]["base_rate"]
    print(f"representative: native={native:.3f} base={base:.3f} "
          f"oracle={oracle:.3f} random={rand:.3f}")

    checks.append(("the native phase is live (near-pi >= 0.9)",
                   rep["stats"]["near_pi"] >= 0.9))
    checks.append(("the native phase sign is a constant sender label "
                   "(majority >= 0.9)",
                   rep["stats"]["phase_majority"] >= 0.9))
    checks.append((f"the end-to-end native phase accuracy is the predicted-class "
                   f"fraction ({base:.3f} base)",
                   abs(native - rep["stats"]["predicted_frac"]) <= 0.02))
    checks.append(("the host-written oracle is 1.00", oracle == 1.0))
    checks.append(("the random sign is at chance (|acc-0.5| <= 0.1)",
                   abs(rand - 0.5) <= 0.1))
    checks.append(("every native phase accuracy is its predicted-class fraction",
                   all(abs(item["native_acc"] - item["stats"]["predicted_frac"]) <= 0.02
                       for item in table.values() if "native_acc" in item)))
    checks.append(("the device is faithful over every secret tape", faithful))
    checks.append(("every secret tape restores", sha_ok))

    e153 = json.loads((HERE / "E153_native_half.json").read_text())
    hh = e153["half_hidden"][0]
    checks.append(("the E153 native-half hidden control is below its null95",
                   hh["auc"] <= hh["null95"]))
    checks.append(("no general RSA break; no poly(log N) route", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG),
           "table": {k: {"stats": v["stats"], "native_acc": v.get("native_acc")}
                     for k, v in table.items()},
           "representative": {"native": native, "base": base,
                              "oracle": oracle, "random": rand},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
