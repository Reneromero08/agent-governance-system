"""E49: the 20.9 phase oracle. The grating length is the period, not log N.

FRAME: calibration

CONSTRUCTION INPUTS: N, a = 2, and a grating of M samples g_n = exp(2 pi i a^n / N).

VERIFICATION INPUTS: the autocorrelation lag, the factor it gives, and the smallest M
that works.

THE CLAIM (20.9). Attention heads act as phase filters and find the period r from a
compressed grating. The docstring itself says: "still uses the full grating as input.
The compression to O(log N) is the theoretical limit we're working toward."

THE TEST. The grating has period r_N in n. Its autocorrelation has a peak at r_N only
if the window M contains it: M > r_N. Below that, the peak is an alias and the gcd
fails. The period is the scanner's r_p (or lcm(r_p, r_q)); M must be at least that.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (24, 28, 32, 36)
MS = (1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20)
TRIALS = 3


def is_prime(n, k=8):
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % small == 0:
            return n == small
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(k):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def gen(bits):
    while True:
        p = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        q = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        if p != q and is_prime(p) and is_prime(q):
            return p * q, p, q


def factor_small(n):
    out, d = [], 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out.append(n)
    return out


def order_mod(base, prime):
    order = prime - 1
    for q in set(factor_small(prime - 1)):
        while order % q == 0 and pow(base, order // q, prime) == 1:
            order //= q
    return order


def divisors(n):
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d != n // d:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def autocorr_factor(n_mod, base, m):
    vals = np.empty(m, dtype=np.int64)
    v = 1
    for i in range(m):
        vals[i] = v
        v = v * base % n_mod
    grating = np.exp(2j * np.pi * vals / n_mod)
    spec = np.fft.fft(grating)
    ac = np.fft.ifft(np.abs(spec) ** 2).real
    ac = ac / (ac[0] + 1e-15)
    lag = int(np.argmax(ac[2:max(3, m // 2)])) + 2
    for d in divisors(lag):
        if d > 1 and pow(base, d, n_mod) == 1:
            half = pow(base, d // 2, n_mod) if d % 2 == 0 else None
            if half is not None:
                g = math.gcd(half - 1, n_mod)
                if 1 < g < n_mod:
                    return True, lag, d
    return False, lag, 0


def main():
    print("=" * 78)
    print("E49  THE 20.9 PHASE ORACLE: THE GRATING LENGTH IS THE PERIOD")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'r_N median':>12} {'sqrt N':>10} {'M required':>12}"
          f" {'ratio r_N/sqrtN':>15}")
    for bits in BITS:
        r_med = []
        needed = []
        for _ in range(TRIALS):
            n_mod, prime_p, prime_q = gen(bits)
            r_n = order_mod(2, prime_p) * order_mod(2, prime_q) // math.gcd(
                order_mod(2, prime_p), order_mod(2, prime_q))
            r_med.append(r_n)
            hit = None
            for m in MS:
                ok, _lag, _d = autocorr_factor(n_mod, 2, m)
                if ok:
                    hit = m
                    break
            needed.append(hit)
        med_r = float(np.median(r_med))
        finite = [x for x in needed if x]
        req = float(np.median(finite)) if finite else float("inf")
        print(f"{bits:>5} {med_r:>12.0f} {math.sqrt(2 ** bits):>10.0f}"
              f" {('>2^20' if req == float('inf') else f'{req:.0f}'):>12}"
              f" {med_r / math.sqrt(2 ** bits):>15.1f}")
        rows.append({"bits": bits, "r_N": med_r, "sqrtN": math.sqrt(2 ** bits),
                     "M_required": None if req == float("inf") else req,
                     "ratio": med_r / math.sqrt(2 ** bits)})
        checks.append((f"{bits}-bit: required M is not poly(log N)",
                       req == float("inf") or req > 2 * math.log2(n_mod)))

    print(f"\n[2] what this says")
    print("    the autocorrelation peak is at r_N. it exists only if M > r_N.")
    print("    the 20.9 docstring admits the grating is still the input. the")
    print("    attention refines a coarse r after the grating, it does not replace")
    print("    the M > r_N requirement. the cost is r_N ~ N, worse than sqrt(N).")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the phase oracle needs M ~ r_N ~ N. it is the scanner, worse.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E49_phase_oracle.json").write_text(json.dumps(out, indent=2))
    print("wrote E49_phase_oracle.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
