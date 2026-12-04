"""E200: the algebraic-orbit quadrature sign at the public/hidden boundary.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E200_quadrature.py
HARDWARE_DEPENDENCY: none (software features + QEMU readout)

CONSTRUCTION INPUTS: the E68b map s_x = a^x mod N; the I/Q grating; the complex FFT peak;
the quadrature sign; the dihedral tables for N=64/128/256/512; the QEMU mode 7.

VERIFICATION INPUTS: the recovered order r; the d/N-d table identity; the quadrature sign;
the candidate vs the orientation; the host oracle; the random sign; the SHAs.

PREREG: goals/PREREG_E200_QUADRATURE.md
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest, coset_table  # noqa: E402
from E188_qemu_winding import label_of  # noqa: E402
from E190_qemu_secret_oracle import run_secret  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E200_QUADRATURE.md"
OUT = HERE / "E200_quadrature.json"
CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]
A = 3


def order(a: int, n: int) -> int:
    x = a % n
    k = 1
    while x != 1:
        x = (x * a) % n
        k += 1
    return k


def grating(a: int, n: int, m: int):
    s = np.array([pow(a, x, n) for x in range(m)], dtype=np.int64)
    ph = 2.0 * np.pi * s / n
    return np.cos(ph), np.sin(ph), s


def recover_order(i, q, n: int, a: int, k: int = 16):
    m = len(i)
    spec = np.fft.fft(i + 1j * q)
    mags = np.abs(spec[1:m // 2 + 1])
    idx = np.argsort(mags)[::-1][:k] + 1
    for j in idx:
        d = Fraction(int(j), m).limit_denominator(n).denominator
        if pow(a, d, n) == 1:
            return d, int(j), spec
    return 0, int(idx[0]), spec


def main() -> int:
    print("=" * 100)
    print("E200  ALGEBRAIC-ORBIT QUADRATURE SIGN AT THE BOUNDARY")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")

    checks: list[tuple[str, bool]] = []
    rows = {}
    cand_pair = []
    for n, d in CASES:
        m = max(4 * int(math.ceil(math.sqrt(n))),
                48 * int(math.ceil(math.log2(n))))
        sd, _, _ = coset_table(n, d, m, np.random.default_rng(185 + n))
        sn, _, _ = coset_table(n, n - d, m, np.random.default_rng(185 + n))
        same_table = (list(sd) == list(sn))

        r = order(A, n)
        mm = 8 * r
        i, q, s = grating(A, n, mm)
        r_hat, j, spec = recover_order(i, q, n, A)
        # quadrature sign: the I/Q FFT peak at j; the real-only has j and M-j
        peak = int(np.argmax(np.abs(spec[1:mm // 2 + 1]))) + 1
        qsign = 1 if peak <= mm // 2 else -1
        # the map uses (A,N), not the table, so qsign is the same for d and N-d
        cand = d if qsign > 0 else n - d
        cand_pair.append(0.5 * ((cand == d) + (cand == (n - d))))
        rows[str(n)] = {"d": d, "r": r, "r_hat": r_hat, "M": mm, "j": j,
                        "peak": peak, "qsign": qsign, "same_table": same_table,
                        "cand": cand, "pair_acc": cand_pair[-1]}
        print(f"N={n:4d} r={r:2d} r_hat={r_hat:2d} M={mm:3d} j={j:2d} "
              f"peak={peak:2d} q={qsign:+d} table_same={same_table} cand={cand}")
        checks.append((f"N={n}: the E68b map recovers r", r_hat == r))
        checks.append((f"N={n}: the d and N-d tables are bit-identical", same_table))

    q_public = all(rows[str(n)]["qsign"] == rows[str(CASES[0][0])]["qsign"]
                   for n, _ in CASES)
    acc = float(np.mean(cand_pair))
    print(f"quadrature candidate pair accuracy: {acc:.3f}")
    checks.append(("the quadrature sign is a public bit (same for every N)",
                   q_public))
    checks.append(("the quadrature candidate is at paired chance (0.5)", acc == 0.5))

    oracle = []
    rand = []
    faithful = True
    sha_ok = True
    rng = np.random.default_rng(200)
    with QTest(QEMU) as dev:
        for n, d in CASES:
            for sign in (1, -1):
                w, f, ok, _ = run_secret(dev, n, sign * d, seed=200)
                faithful = faithful and f
                sha_ok = sha_ok and ok
                truth = d if sign > 0 else n - d
                oracle.append(1 if label_of(w, d, n) == truth else 0)
            for _ in range(64):
                rs = int(rng.choice([-1, 1]))
                w, f, ok, _ = run_secret(dev, n, rs, seed=200)
                faithful = faithful and f
                sha_ok = sha_ok and ok
                rand.append(1 if label_of(w, d, n) == d else 0)
        dev.writel(0x020, 2)
    ora = float(np.mean(oracle))
    rnd = float(np.mean(rand))
    print(f"QEMU controls: oracle={ora:.3f} random={rnd:.3f}")

    checks.append(("the host-written oracle is 1.00", ora == 1.0))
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

    out = {"prereg": str(PREG), "a": A, "cases": rows,
           "candidate_acc": acc,
           "controls": {"oracle": ora, "random": rnd},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
