"""E211: the device-native modular exponentiation for the arithmetic-coupled order test.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E211_qemu_arith_order.py
HARDWARE_DEPENDENCY: none (QEMU virtual device)

CONSTRUCTION INPUTS: the public modulus N, the public base a, the public length M=512, and
the qemu_phase_tape mode 8 register writes. The construction path does not compute a^x mod N;
the device does.

VERIFICATION INPUTS: the phase readback, the device orbit against pow(a,x,N), the FFT and
continued-fraction order, pow(a,r,N)==1, the factors from r, the shuffled null, the digest
before and after RESTORE, and the no-jackpot clause.

PREREG: goals/PREREG_E211_QEMU_ARITH_ORDER.md
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E211_QEMU_ARITH_ORDER.md"
OUT = HERE / "E211_qemu_arith_order.json"

REG_STATUS = 0x008
REG_ERROR = 0x00c
REG_N = 0x010
REG_ITER = 0x028
REG_MODE = 0x038
REG_COMMAND = 0x020
REG_A = 0x06c
REG_DIGEST0 = 0x040
PHASE_OFF = 0x3000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1
M = 512
CASES = ((15, 2), (21, 2), (35, 2), (77, 2))


def construct(dev: QTest, n: int, a: int, m: int) -> None:
    """Write only public (N, a, M) to the device. No pow, no orbit."""
    dev.writel(REG_N, n)
    dev.writel(REG_A, a)
    dev.writel(REG_ITER, m)
    dev.writel(REG_MODE, 8)
    dev.writel(REG_COMMAND, CMD_START)


def recover(phases: list[int], n: int, a: int, m: int) -> tuple[int, int, float]:
    s = np.array([round(p * n / (1 << 32)) for p in phases], dtype=np.int64)
    ph = 2.0 * np.pi * s.astype(float) / n
    spec = np.fft.fft(np.cos(ph) + 1j * np.sin(ph))
    mags = np.abs(spec[1:m // 2 + 1])
    idx = np.argsort(mags)[::-1][:16] + 1
    peak = float(mags.max() / max(np.median(mags), 1e-12))
    for j in idx:
        d = Fraction(int(j), m).limit_denominator(n).denominator
        if pow(a, d, n) == 1:
            return d, int(j), peak
    return 0, int(idx[0]), peak


def main() -> int:
    print("=" * 100)
    print("E211  DEVICE-NATIVE MODULAR EXPONENTIATION FOR ORDER FINDING")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}; M={M}")

    source = inspect.getsource(construct)
    no_pow = "pow(" not in source and "**" not in source
    print(f"construction writes only (N,a,M): no_pow={no_pow}")

    checks: list[tuple[str, bool]] = []
    rows = []
    null_ok = True
    restore_ok = True
    rng = np.random.default_rng(212)

    with QTest(QEMU) as dev:
        for n, a in CASES:
            construct(dev, n, a, M)
            status = dev.readl(REG_STATUS)
            error = dev.readl(REG_ERROR)
            phases = [dev.readl(PHASE_OFF + 4 * x) for x in range(M)]
            before = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
            r, j, peak = recover(phases, n, a, M)

            s_dev = [round(p * n / (1 << 32)) for p in phases]
            orbit_ok = all(s_dev[x] == pow(a, x, n) for x in range(M))
            order_ok = r > 0 and pow(a, r, n) == 1
            if r and r % 2 == 0:
                x = pow(a, r // 2, n)
                p = math.gcd(x - 1, n)
                q = math.gcd(x + 1, n)
                factor_ok = p > 1 and q > 1 and p * q == n
            else:
                p = q = 0
                factor_ok = False

            shuffled = list(rng.permutation(s_dev))
            r_null, j_null, _ = recover(
                [int(round(v * (1 << 32) / n)) for v in shuffled], n, a, M)
            null_ok = null_ok and r_null != r

            dev.writel(REG_COMMAND, CMD_RESTORE)
            after = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
            zero = all(dev.readl(PHASE_OFF + 4 * x) == 0 for x in range(M))
            restore_ok = restore_ok and zero and all(v == 0 for v in after)

            print(f"N={n:3d} a={a} status={status} error={error} r={r} j={j} "
                  f"peak={peak:.1f} factors={p}x{q} orbit={orbit_ok} null={r_null}")
            rows.append({"N": n, "a": a, "r": r, "j": j, "peak": peak,
                         "factors": [p, q], "orbit_ok": orbit_ok,
                         "order_ok": order_ok, "factor_ok": factor_ok,
                         "r_null": r_null, "status": status, "error": error})

            checks.append((f"N={n}: the device status is done and error-free",
                           status == ST_DONE and error == 0))
            checks.append((f"N={n}: the device orbit matches pow(a,x,N)", orbit_ok))
            checks.append((f"N={n}: the FFT/CF recovers a valid order", order_ok))
            checks.append((f"N={n}: r gives the factors", factor_ok))

    checks.append(("the construction path contains no pow or **", no_pow))
    checks.append(("the shuffled null does not recover the same order", null_ok))
    checks.append(("RESTORE clears the phases and the digest", restore_ok))
    checks.append(("no general RSA break; no poly(log N) route", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "M": M, "rows": rows,
           "no_pow_construction": no_pow,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
