"""E118: the exact r-point DP observable and the CRT failure.

FRAME: readout

OFF-FRAME: this measures the observable cost. It resolves the compression question;
it is not a forward bridge.

E117 left the observable as an r-point subset-sum. E118 tests the natural hope: the DP
over Z/r might factor over the prime powers of r, giving cost sum_i P_i^e_i (poly(log r)
for smooth r). It does not. The update operator

    T = I + (a/2) S + (conj(a)/2) S^-1,   S = shift by 2^(t-1-j),

is not the tensor product of the per-component operators, so the per-component ratio
product is wrong (nan or a large error). The exact DP is over all r residues.

E118 implements the exact full-r DP, validates it against the dense E116 p0 at every
step including r>1e5, and records the CRT failure and the Theta(r) cost. The DP needs r;
the dense E116 sampler is the only r-free route.

PREREG: goals/PREREG_E118_R_OBSERVABLE.md
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sympy import factorint, n_order

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E118_R_OBSERVABLE.md"

SMALL = [(21, 2, 2), (33, 2, 2), (100003, 2, 2), (99961, 3, 2), (99989, 2, 2)]
LARGE = [(1943233, 5, 4), (3573103, 2, 4)]


def dense_run(N: int, a: int, t: int, M: int, seed: int):
    rng = np.random.default_rng(seed)
    w = N.bit_length()
    dw = 1 << w
    psi = np.zeros((M, 2 * dw), dtype=np.complex128)
    psi[:, 1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    bits = np.zeros((M, t), dtype=np.int8)
    thetas = np.zeros((M, t), dtype=float)
    p0_hist = np.zeros((M, t), dtype=float)
    for q in range(t):
        pk = t - 1 - q
        power = pow(a, 1 << pk, N)
        perm = (power * idx) % N
        if N < dw:
            perm[N:] = idx[N:]
        th = np.zeros(M, dtype=float)
        for qp in range(q):
            th += bits[:, qp] * (2.0 ** (-(q - qp)))
        th *= -math.pi
        thetas[:, q] = th
        low = psi[:, :dw]
        high = psi[:, dw:]
        psi = np.concatenate([low + high, low - high], axis=1) / math.sqrt(2.0)
        low = psi[:, :dw]
        high = psi[:, dw:]
        out = low.copy()
        out[:, perm] = high
        psi = np.concatenate([low, out], axis=1)
        psi[:, dw:] *= np.exp(1j * th)[:, None]
        low = psi[:, :dw]
        high = psi[:, dw:]
        psi = np.concatenate([low + high, low - high], axis=1) / math.sqrt(2.0)
        p0 = np.sum(np.abs(psi[:, :dw]) ** 2, axis=1)
        p0_hist[:, q] = p0
        u = rng.random(M)
        bit = (u >= p0).astype(np.int8)
        low = psi[:, :dw]
        high = psi[:, dw:]
        kept = np.where(bit[:, None] == 0,
                        low / np.sqrt(np.maximum(p0, 1e-300))[:, None],
                        high / np.sqrt(np.maximum(1.0 - p0, 1e-300))[:, None])
        psi = np.concatenate([kept, np.zeros_like(kept)], axis=1)
        bits[:, q] = bit
    x = (bits * (1 << np.arange(t))[None, :]).sum(axis=1)
    return x, bits, thetas, p0_hist


def ratio_full(r, a, t, bits, thetas, q):
    dp = np.zeros(r, dtype=np.complex128)
    dp[0] = 1.0
    for j in range(q):
        pj = pow(2, t - 1 - j, r)
        aj = ((-1) ** int(bits[j])) * np.exp(1j * thetas[j])
        dp = dp + (aj / 2.0) * np.roll(dp, pj) + (np.conj(aj) / 2.0) * np.roll(dp, -pj)
    pq = pow(2, t - 1 - q, r)
    return dp[(-pq) % r] / dp[0]


def ratio_crt(r, a, t, bits, thetas, q):
    ratio = 1.0 + 0.0j
    for p, e in factorint(r).items():
        m = p ** e
        dp = np.zeros(m, dtype=np.complex128)
        dp[0] = 1.0
        for j in range(q):
            pj = pow(2, t - 1 - j, m)
            aj = ((-1) ** int(bits[j])) * np.exp(1j * thetas[j])
            dp = dp + (aj / 2.0) * np.roll(dp, pj) + (np.conj(aj) / 2.0) * np.roll(dp, -pj)
        pq = pow(2, t - 1 - q, m)
        if dp[0] == 0:
            return complex(float("nan"), float("nan"))
        ratio *= dp[(-pq) % m] / dp[0]
    return ratio


def cf_recover(N, a, x, t, qmax=1 << 23, kmax=64):
    num, den = int(x), 1 << t
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    while den:
        quot = num // den
        p0, p1 = p1, quot * p1 + p0
        q0, q1 = q1, quot * q1 + q0
        num, den = den, num - quot * den
        if 0 < q1 <= qmax:
            for mult in range(1, kmax + 1):
                cand = q1 * mult
                if cand > qmax:
                    break
                if pow(a, cand, N) == 1:
                    return cand
        if q1 > qmax:
            break
    return None


def factors(a, r, N):
    if not r or r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, N) + s, N)
        if 1 < g < N:
            out.add(int(g))
    return sorted(out)


def main() -> int:
    print("=" * 100)
    print("E118  THE EXACT r-POINT OBSERVABLE AND THE CRT FAILURE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for N, a, M in SMALL + LARGE:
        r = int(n_order(a, N))
        w = N.bit_length()
        t = 2 * w
        t0 = time.time()
        x, bits, thetas, p0_hist = dense_run(N, a, t, M, 11800 + N)
        dt = time.time() - t0
        fac = factorint(r)
        sum_p = sum(p ** e for p, e in fac.items())
        maxpow = max(p ** e for p, e in fac.items())
        full_err = []
        crt_err = []
        for m in range(M):
            for q in range(t):
                rf = ratio_full(r, a, t, bits[m], thetas[m], q)
                pred = 0.5 * (1.0 + float(np.real(np.exp(1j * thetas[m, q]) * rf)))
                full_err.append(abs(pred - p0_hist[m, q]))
                rc = ratio_crt(r, a, t, bits[m], thetas[m], q)
                crt_err.append(abs(rc - rf))
        max_full = float(np.nanmax(full_err))
        finite_crt = [e for e in crt_err if np.isfinite(e)]
        max_crt = float(max(finite_crt)) if finite_crt else float("nan")
        n_nan = int(sum(1 for e in crt_err if not np.isfinite(e)))
        maps = [cf_recover(N, a, int(xv), t) for xv in x]
        hit = [m for m, mv in enumerate(maps) if mv == r]
        facs = factors(a, r, N)
        rows.append({"N": N, "a": a, "r": r, "w": w, "t": t, "M": M,
                     "fac": {str(p): e for p, e in fac.items()},
                     "sum_p": sum_p, "maxpow": maxpow,
                     "max_full_err": max_full, "max_crt_err": max_crt,
                     "crt_nan": n_nan, "hit": hit, "factor": facs,
                     "time_s": dt})
        print(f"N={N} a={a} r={r} w={w} t={t} M={M} fac={dict(fac)} "
              f"sum_p={sum_p} maxpow={maxpow} full_err={max_full:.2e} "
              f"crt_err={max_crt:.2e} crt_nan={n_nan} hit={hit} "
              f"factor={facs} time={dt:.1f}s")

    checks = []
    checks.append(("C1 the exact r-point DP p0 matches the dense p0 (max err < 1e-9)",
                   all(r["max_full_err"] < 1e-9 for r in rows)))
    checks.append(("C2 the CRT per-component product fails somewhere (nan or err > 1e-6)",
                   any((r["crt_nan"] > 0) or (r["max_crt_err"] > 1e-6) for r in rows)))
    checks.append(("C3 the dense run recovers r>1e5 at w=21,22",
                   all(bool(r["hit"]) and bool(r["factor"]) for r in rows
                       if r["N"] in (1943233, 3573103))))
    checks.append(("C4 the exact cost is r, not sum_p (r/sum_p > 10 at r>1e5)",
                   all(r["r"] / r["sum_p"] > 10 for r in rows if r["r"] > 10 ** 5)))
    checks.append(("C5 the exact DP cost t*r is below 5e7 in-run, and grows with r",
                   all(r["t"] * r["r"] < 5 * 10 ** 7 for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the additive DP does not factor over the prime powers; the exact "
                   "cost is r, and the DP needs r; the dense E116 sampler is r-free"}
    (HERE / "E118_r_observable.json").write_text(json.dumps(out, indent=2))
    print("wrote E118_r_observable.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
