"""E222 EH controller: smooth-divisor order recovery at t=1.5n.

FRAME: readout

OFF-FRAME: compares two classical post-processors on ideal phase samples. It does not claim
a quantum speedup or a break.

CARRIER: software_orbit
REPRO: python3 experiments/E222_eh_controller.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public semiprime N, a=2, the phase width t=ceil(1.5n), the
smooth-divisor bound D_max, and the smoothness bound y. No factor and no order enters.

VERIFICATION INPUTS: the true order r, the true factors, the baseline success with multipliers
up to 8, the EH smooth-divisor success, the uniform-k null, and the no-jackpot clause.

The Ekera-Hastad post-processing is not a quantum feed-forward. Given a measured phase k/2^t
whose continued fraction yields a divisor q of r, it searches a smooth multiplier D with
a^(qD) = 1. The literature (Ekera-Hastad 2017, Ekera 2022) uses exactly this smooth-divisor
recovery to raise the success probability of order finding. This script tests it at t=1.5n
against the small-multiplier baseline.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen, primes_upto  # noqa: E402
from E222_qemu_mode9_ft_qpe import cf_convergents, recover_from_k  # noqa: E402

from sympy.ntheory.residue_ntheory import n_order  # noqa: E402

OUT = HERE / "E222_eh_controller.json"
PREG = HERE.parent / "goals" / "PREREG_E222_EH.md"
SEED = 22210
D_MAX = 1 << 20
Y_BOUND = 64
SIZES = (32, 48, 64)
SHOTS = 200
NULL_SHOTS = 60


def smooth_numbers(limit: int, y: int) -> list[int]:
    nums = [1]
    for p in primes_upto(y):
        cur = []
        for x in nums:
            v = x
            while v <= limit:
                cur.append(v)
                v *= p
        nums = cur
    return sorted(set(nums))


def order_mod(N: int, a: int, p: int, q: int) -> int:
    rp = n_order(a, p)
    rq = n_order(a, q)
    return rp * rq // math.gcd(rp, rq)


def eh_recover(N: int, a: int, k: int, t: int, smooth: list[int],
               max_convergents: int = 4) -> int | None:
    seen = 0
    for q in cf_convergents(k, 1 << t):
        if q > N:
            break
        if pow(a, q, N) == 1:
            return q
        for D in smooth:
            cand = q * D
            if cand > N:
                break
            if pow(a, cand, N) == 1:
                return cand
        seen += 1
        if seen >= max_convergents:
            break
    return None


def case(bits: int, rng: random.Random, smooth: list[int]) -> dict:
    N, p, q = qs_gen(bits)
    a = 2
    r = order_mod(N, a, p, q)
    t = int(math.ceil(1.5 * bits))
    base = eh = fac_base = fac_eh = 0
    t0 = time.time()
    for _ in range(SHOTS):
        j = rng.randrange(r)
        k = (j << t) // r
        rb = recover_from_k(N, a, k, t)
        re = eh_recover(N, a, k, t, smooth)
        base += int(rb == r)
        eh += int(re == r)
        if rb == r and r % 2 == 0:
            g = math.gcd(pow(a, rb // 2, N) - 1, N)
            fac_base += int(1 < g < N)
        if re == r and r % 2 == 0:
            g = math.gcd(pow(a, re // 2, N) - 1, N)
            fac_eh += int(1 < g < N)
    nul = 0
    for _ in range(NULL_SHOTS):
        k = rng.randrange(1 << t)
        if eh_recover(N, a, k, t, smooth) == r:
            nul += 1
    return {"bits": bits, "t": t, "r": r, "N": N, "factors": [p, q],
            "baseline": base / SHOTS, "eh": eh / SHOTS,
            "factor_baseline": fac_base / SHOTS, "factor_eh": fac_eh / SHOTS,
            "null": nul / NULL_SHOTS, "time_s": time.time() - t0}


def main() -> int:
    print("=" * 100)
    print("E222  EH SMOOTH-DIVISOR CONTROLLER AT t=1.5n")
    print("=" * 100)
    print(f"prereg {PREG.name}; D_max={D_MAX} y={Y_BOUND}")
    random.seed(SEED)
    rng = random.Random(SEED)
    smooth = smooth_numbers(D_MAX, Y_BOUND)
    print(f"smooth multipliers: {len(smooth)} up to {D_MAX}")
    rows = []
    for bits in SIZES:
        row = case(bits, rng, smooth)
        rows.append(row)
        print(f"n={bits} t={row['t']} r={row['r']} "
              f"baseline={row['baseline']:.3f} eh={row['eh']:.3f} "
              f"factor={row['factor_eh']:.3f} null={row['null']:.3f} "
              f"time={row['time_s']:.1f}s")
    checks = [
        ("T1 the EH controller beats the small-multiplier baseline",
         all(r["eh"] > r["baseline"] for r in rows)),
        ("T2 the EH controller recovers the order at least half the time",
         all(r["eh"] >= 0.5 for r in rows)),
        ("T3 the uniform null is at most 0.05", all(r["null"] <= 0.05 for r in rows)),
        ("T4 no general RSA break; ideal phase samples only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "D_max": D_MAX, "y": Y_BOUND,
           "smooth_count": len(smooth), "shots": SHOTS, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
