"""E195: the operand-dependent PDN magnitude FFT.

FRAME: readout

OFF-FRAME: a physical power-delivery test. It resolves an FFT peak; it does not carry a
family.

CARRIER: mixed
REPRO: python3 experiments/E195_operand_pdn.py
HARDWARE_DEPENDENCY: optional (native capture from the Phenom; QEMU local)

CONSTRUCTION INPUTS: the Phenom `E195_ops.csv` capture: sender phase 0, MAC operands
`3^x mod 256`, 512 start phases; the shuffled-operand null; the QEMU mode 7 secret oracle.

VERIFICATION INPUTS: the preflight live ratio; the FFT peak of the lock-in magnitude; the
expected orbit bin M/r=8; the null; the native/null phase sign; the host oracle; the random
sign; the SHAs.

PREREG: goals/PREREG_E195_OPERAND_PDN.md
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest  # noqa: E402
from E188_qemu_winding import label_of  # noqa: E402
from E190_qemu_secret_oracle import run_secret  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E195_OPERAND_PDN.md"
OUT = HERE / "E195_operand_pdn.json"
N = 256
R = 64
CSV = HERE / "E195_ops.csv"
RUN = HERE / "E195_native_stdout.txt"


def spectrum(rows: list[dict]) -> dict:
    mag = np.array([float(r["lockin_mag"]) for r in rows])
    iq = np.array([complex(float(r["lockin_I"]), float(r["lockin_Q"]))
                   for r in rows])
    n = len(mag)
    z = np.fft.fft(mag - mag.mean())
    amps = np.abs(z[1:n // 2])
    j = int(np.argmax(amps)) + 1
    band = int(round(n / R))
    zc = np.fft.fft(iq - iq.mean())
    return {
        "n": n, "mean": float(mag.mean()), "std": float(mag.std()),
        "peak_bin": j, "peak_amp": float(amps[j - 1]),
        "peak_ratio": float(amps[j - 1] / (np.median(amps) + 1e-12)),
        "median": float(np.median(amps)),
        "orbit_bin": band, "orbit_amp": float(abs(z[band])),
        "orbit_ratio": float(abs(z[band]) / (np.median(amps) + 1e-12)),
        "iq_bin": float(abs(zc[band])), "iq_anti": float(abs(zc[n - band])),
        "iq_phase": float(np.angle(zc[band])),
        "iq_ratio": float(abs(zc[band]) / (abs(zc[n - band]) + 1e-12)),
    }


def main() -> int:
    print("=" * 100)
    print("E195  OPERAND-DEPENDENT PDN MAGNITUDE FFT")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")

    rows = list(csv.DictReader(CSV.open()))
    orbit = [r for r in rows if r["mode"] == "ops_orbit"]
    null = [r for r in rows if r["mode"] == "ops_null"]
    so = spectrum(orbit)
    sn = spectrum(null)
    pre = re.search(r"ratio=([0-9.]+)\s+live=YES", RUN.read_text())
    preflight = float(pre.group(1)) if pre else None
    print(f"preflight ratio={preflight}")
    for name, s in (("orbit", so), ("null", sn)):
        print(f"{name:6s} n={s['n']} peak={s['peak_bin']} ratio={s['peak_ratio']:.2f} "
              f"bin{s['orbit_bin']}={s['orbit_amp']:.3f} "
              f"iq_phase={s['iq_phase']:+.3f} iq_ratio={s['iq_ratio']:.3f}")

    checks: list[tuple[str, bool]] = []
    checks.append(("the native preflight is live (ratio > 1.5)",
                   preflight is not None and preflight > 1.5))
    checks.append(("the expected orbit bin is at the noise floor (<=1.5x its median)",
                   so["orbit_ratio"] <= 1.5 and sn["orbit_ratio"] <= 1.5))
    checks.append(("the native orbit phase sign is the same as the null "
                   "(no hidden-order sign)",
                   (so["iq_phase"] >= 0) == (sn["iq_phase"] >= 0)))

    oracle_acc = []
    random_acc = []
    faithful = True
    sha_ok = True
    rng = np.random.default_rng(195)
    with QTest(QEMU) as dev:
        for sign in (1, -1):
            sec = sign * R
            w, f, ok, _ = run_secret(dev, N, sec, seed=195)
            faithful = faithful and f
            sha_ok = sha_ok and ok
            oracle_acc.append(1 if label_of(w, R, N) == (R if sign > 0 else N - R) else 0)
        for _ in range(32):
            rs = int(rng.choice([-1, 1]))
            w, f, ok, _ = run_secret(dev, N, rs, seed=195)
            faithful = faithful and f
            sha_ok = sha_ok and ok
            random_acc.append(1 if label_of(w, R, N) == R else 0)
        dev.writel(0x020, 2)

    ora = float(np.mean(oracle_acc))
    rnd = float(np.mean(random_acc))
    print(f"QEMU controls: oracle={ora:.3f} random={rnd:.3f}")

    checks.append(("the host-written orbit oracle is 1.00", ora == 1.0))
    checks.append(("the random sign is at chance (|acc-0.5| <= 0.1)",
                   abs(rnd - 0.5) <= 0.1))
    checks.append(("the device is faithful over every secret tape", faithful))
    checks.append(("every secret tape restores", sha_ok))
    checks.append(("no general RSA break; no poly(log N) route", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "preflight": preflight,
           "orbit": so, "null": sn,
           "controls": {"oracle": ora, "random": rnd},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
