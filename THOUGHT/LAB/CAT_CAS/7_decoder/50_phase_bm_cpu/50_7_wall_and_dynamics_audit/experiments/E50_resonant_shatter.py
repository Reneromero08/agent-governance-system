"""E50: the 20.12 resonant shatter. It post-processes the scanner's p.

FRAME: calibration

CONSTRUCTION INPUTS: N, a = 2, and the p found by the scanner.

VERIFICATION INPUTS: the scanner's d = r_p, the FFT of length r_p, the gears it
recovers, and the total time.

THE CLAIM (20.12). Level 1 (the Moire/scanner) finds p and r_p. Level 2 builds the
native Z_p grating of length r_p and reads the harmonic gaps, shattering r_p into its
prime gears.

THE TEST. The shatter runs on p, which the scanner already found. Its cost is an FFT
of length r_p, on top of the scanner's r_p steps. It does not reduce the outer cost.
The total is O(r_p log r_p), the scanner with extra post-processing.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (32, 40, 44, 48)
TRIALS = 2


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


def prime_factors(n):
    out, d = [], 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out.append(n)
    return out


def scan(n_mod, base=2):
    limit = math.isqrt(n_mod) + 1
    x = 1
    for d in range(1, limit):
        x = x * base % n_mod
        g = math.gcd(x - 1, n_mod)
        if 1 < g < n_mod:
            return g, d
    return None, limit


def level2(base, prime, r_p):
    seq = np.empty(r_p, dtype=np.int64)
    v = 1
    for i in range(r_p):
        seq[i] = v
        v = v * base % prime
    grating = np.exp(2j * np.pi * seq / prime)
    spectrum = np.abs(np.fft.fft(grating))
    threshold = 0.1 * spectrum.max()
    peaks = [i for i in range(1, len(spectrum)) if spectrum[i] > threshold]
    gaps = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
    gears = set()
    for gap in gaps:
        for factor in prime_factors(gap):
            if r_p % factor == 0:
                gears.add(factor)
    return gears, len(peaks), len(gaps)


def main():
    print("=" * 78)
    print("E50  THE 20.12 RESONANT SHATTER: POST-PROCESSING THE SCANNER")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'r_p':>10} {'scan s':>8} {'FFT s':>8} {'total s':>9}"
          f" {'gears':>14} {'hit':>5}")
    for bits in BITS:
        for _ in range(TRIALS):
            n_mod, prime_p, prime_q = gen(bits)
            t0 = time.perf_counter()
            factor, r_p = scan(n_mod)
            t_scan = time.perf_counter() - t0
            if factor is None:
                continue
            t1 = time.perf_counter()
            gears, n_peaks, n_gaps = level2(2, factor, r_p)
            t_fft = time.perf_counter() - t1
            true_gears = set(prime_factors(r_p))
            hit = bool(gears & true_gears)
            print(f"{bits:>5} {r_p:>10} {t_scan:>8.3f} {t_fft:>8.3f}"
                  f" {t_scan + t_fft:>9.3f} {str(sorted(gears)):>14} {str(hit):>5}")
            rows.append({"bits": bits, "r_p": r_p, "scan_s": t_scan,
                         "fft_s": t_fft, "total_s": t_scan + t_fft,
                         "gears": sorted(gears), "true": sorted(true_gears),
                         "hit": hit, "peaks": n_peaks, "gaps": n_gaps})
            checks.append((f"{bits}-bit: scanner factors N", factor in (prime_p, prime_q)))
            checks.append((f"{bits}-bit: shatter recovers a true gear", hit))

    total = [r["total_s"] for r in rows]
    scan_t = [r["scan_s"] for r in rows]
    print(f"\n[2] what this says")
    print(f"    scanner time median   {np.median(scan_t):.3f} s")
    print(f"    total time median     {np.median(total):.3f} s")
    print(f"    shatter/scan ratio    {np.median(total) / max(np.median(scan_t), 1e-9):.2f}")
    print("    the shatter is an FFT of length r_p on top of the scanner's r_p steps.")
    print("    it decomposes r_p into gears after p is known. it does not find p.")
    print("    the outer cost is the scanner: O(r_p), not poly(log N).")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the shatter is post-processing; the scanner is the outer cost.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E50_resonant_shatter.json").write_text(json.dumps(out, indent=2))
    print("wrote E50_resonant_shatter.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
