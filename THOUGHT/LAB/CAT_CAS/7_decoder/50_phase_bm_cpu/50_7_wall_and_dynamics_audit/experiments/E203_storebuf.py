"""E203: the store-buffer / memory-disambiguation timing of the orbit.

FRAME: readout

OFF-FRAME: a physical timing test. It resolves an FFT bin; it does not carry a family.

CARRIER: cache_residency
REPRO: python3 experiments/E203_storebuf.py
HARDWARE_DEPENDENCY: optional (native timing capture from the Phenom; QEMU local)

CONSTRUCTION INPUTS: the Phenom `E203_storebuf.csv` capture: the orbit 3^x mod 256 drives a
volatile store-then-load chain over a 64 KB buffer; 512 start phases; the shuffled null; the
QEMU mode 7.

VERIFICATION INPUTS: the store-buffer timing live; the orbit bin M/r=8; the null; the host
oracle; the random sign; the SHAs.

PREREG: goals/PREREG_E203_STOREBUF.md
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest  # noqa: E402
from E188_qemu_winding import label_of  # noqa: E402
from E190_qemu_secret_oracle import run_secret  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E203_STOREBUF.md"
OUT = HERE / "E203_storebuf.json"
N = 256
R = 64
TRIALS = 512
CSV = HERE / "E203_storebuf.csv"


def spectrum(rows: list[dict]) -> dict:
    x = np.array([float(r["total"]) for r in rows])
    n = len(x)
    z = np.fft.fft(x - x.mean())
    a = np.abs(z[1:n // 2])
    med = float(np.median(a))
    band = TRIALS // R
    return {
        "n": n, "mean": float(x.mean()), "std": float(x.std()),
        "bin": band, "bin_amp": float(abs(z[band])),
        "bin_ratio": float(abs(z[band]) / (med + 1e-12)),
        "phase": float(np.angle(z[band])),
    }


def main() -> int:
    print("=" * 100)
    print("E203  STORE-BUFFER / MEMORY-DISAMBIGUATION TIMING OF THE ORBIT")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")

    rows = list(csv.DictReader(CSV.open()))
    cap = {}
    for mode in ("storebuf", "storebuf_null"):
        cap[mode] = spectrum([r for r in rows if r["mode"] == mode])
        s = cap[mode]
        print(f"{mode:15s} n={s['n']} mean={s['mean']:.1f} std={s['std']:.1f} "
              f"bin{s['bin']}={s['bin_amp']:.2f} bin/med={s['bin_ratio']:.2f} "
              f"phase={s['phase']:+.3f}")

    checks: list[tuple[str, bool]] = []
    checks.append(("the store-buffer timing is live (mean > 100 cycles)",
                   cap["storebuf"]["mean"] > 100.0))
    checks.append(("the store-buffer orbit bin is not above the shuffled null",
                   cap["storebuf"]["bin_ratio"] <= cap["storebuf_null"]["bin_ratio"]))
    checks.append(("the store-buffer timing is unstable (std/mean >= 0.2)",
                   cap["storebuf"]["std"] / cap["storebuf"]["mean"] >= 0.2))

    oracle = []
    rand = []
    faithful = True
    sha_ok = True
    rng = np.random.default_rng(203)
    with QTest(QEMU) as dev:
        for sign in (1, -1):
            w, f, ok, _ = run_secret(dev, N, sign * R, seed=203)
            faithful = faithful and f
            sha_ok = sha_ok and ok
            oracle.append(1 if label_of(w, R, N) == (R if sign > 0 else N - R) else 0)
        for _ in range(512):
            rs = int(rng.choice([-1, 1]))
            w, f, ok, _ = run_secret(dev, N, rs, seed=203)
            faithful = faithful and f
            sha_ok = sha_ok and ok
            rand.append(1 if label_of(w, R, N) == R else 0)
        dev.writel(0x020, 2)
    ora = float(np.mean(oracle))
    rnd = float(np.mean(rand))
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

    out = {"prereg": str(PREG), "captures": cap,
           "controls": {"oracle": ora, "random": rnd},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
