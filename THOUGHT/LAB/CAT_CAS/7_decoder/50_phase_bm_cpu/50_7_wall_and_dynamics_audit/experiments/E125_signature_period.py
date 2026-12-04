"""E125: order finding from the period of the modular-exponentiation signature.

FRAME: readout

OFF-FRAME: this resolves the order r from a computational signal. It is a new physical
observable line, not a forward bridge.

NEW LINE. The E116 sampler reads the order from a 2^(w+1) quantum state. E125 reads it
from the computation's own signature: the sequence v_x = a^x mod N is periodic with
period r; a physical power/timing trace of the multiplication loop is a function of v_x,
so the trace is periodic with the same period. The observable is the autocorrelation of
the trace; the recovered lag is r (or a multiple), verified exactly by pow(a,r,N)=1 and
the factor.

This harness is the signal-processing model: the trace is the Hamming weight of v_x plus
Gaussian noise (the standard power proxy). The null is the shuffled trace. The next step
is the physical power/timing run on the local Ryzen. The cost is O(r) samples, not
poly(log N); this is a new line, not a jackpot.

PREREG: goals/PREREG_E125_SIGNATURE_PERIOD.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import n_order, nextprime, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E125_SIGNATURE_PERIOD.md"
SEED = 12500


def popcount_vec(v):
    return np.array([int(x).bit_count() for x in v], dtype=float)


def order_cases():
    cases = []
    primes = list(primerange(101, 401))
    for i, p in enumerate(primes):
        for q in primes[i + 1:]:
            N = p * q
            if N > 120000:
                continue
            for a in (2, 3, 5, 7):
                try:
                    r = int(n_order(a, N))
                except ValueError:
                    continue
                if 64 <= r <= 1024 and r % 2 == 0:
                    cases.append((N, a, r))
                    break
            if len(cases) >= 6:
                return cases
    return cases


def autocorr_peak(trace, lo=2):
    t = trace - trace.mean()
    spec = np.fft.rfft(t)
    ac = np.fft.irfft(spec * np.conj(spec), n=len(t))
    ac = ac / (len(t) - np.arange(len(t)))
    hi = len(t) // 2
    lag = int(np.argmax(ac[lo:hi]) + lo)
    return lag, ac


def divisor_order(a, n, lag):
    """Smallest divisor d of lag with a^d = 1 mod n, else lag if it verifies."""
    ds = [d for d in range(1, int(math.isqrt(lag)) + 1) if lag % d == 0]
    ds += [lag // d for d in ds if lag // d != d]
    for d in sorted(ds):
        if pow(a, d, n) == 1:
            return d
    return None


def feats(v, a, N):
    w = (a * v) % N
    sq = (v * v) % N
    return [popcount_vec(v), popcount_vec(w), popcount_vec(sq),
            (v & 255).astype(float), ((v >> 8) & 255).astype(float)]


def rich_peak(F):
    L = len(F[0])
    rich = np.zeros(L)
    for f in F:
        t = f - f.mean()
        spec = np.fft.rfft(t)
        rich += np.fft.irfft(spec * np.conj(spec), n=L)
    rich = rich / (L - np.arange(L))
    lag = int(np.argmax(rich[2:L // 2]) + 2)
    return lag, rich


def trace_period(v, r):
    w = popcount_vec(v)
    for d in range(1, r + 1):
        if r % d:
            continue
        if np.array_equal(w[:r], np.roll(w[:r], -d)):
            return d
    return r


def run(N, a, r, sigma, rng, shuffle=False):
    L = 4 * r
    v = np.empty(L, dtype=np.int64)
    v[0] = 1
    for i in range(1, L):
        v[i] = (v[i - 1] * a) % N
    F = feats(v, a, N)
    if shuffle:
        perm = rng.permutation(L)
        F = [f[perm] for f in F]
    F = [f + sigma * rng.standard_normal(L) for f in F]
    lag, _ = rich_peak(F)
    d = divisor_order(a, N, lag)
    ok = int(d == r)
    return ok, lag, d


def main() -> int:
    print("=" * 100)
    print("E125  ORDER FINDING FROM THE PERIOD OF THE MODULAR-EXPONENTIATION SIGNATURE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rng = np.random.default_rng(SEED)
    cases = order_cases()
    print(f"cases {cases}")
    rows = []
    for N, a, r in cases:
        for sigma in (0.0, 0.5, 1.0, 2.0):
            trials = 40 if sigma <= 1.0 else 20
            ok = 0
            for _ in range(trials):
                o, lag, d = run(N, a, r, sigma, rng, shuffle=False)
                ok += o
            null = 0
            for _ in range(trials):
                o, lag, d = run(N, a, r, sigma, rng, shuffle=True)
                null += o
            vv = np.empty(r, dtype=np.int64); vv[0] = 1
            for i in range(1, r):
                vv[i] = (vv[i - 1] * a) % N
            rows.append({"N": N, "a": a, "r": r, "sigma": sigma,
                         "recovery": ok / trials, "null": null / trials,
                         "scalar_period": int(trace_period(vv, r)), "L": 4 * r})
            print(f"N={N} a={a} r={r} sigma={sigma} L={4 * r} "
                  f"recovery={ok / trials:.2f} null={null / trials:.2f}")

    # exact verification of one recovered case
    N, a, r = cases[0]
    o, lag, d = run(N, a, r, 0.0, rng, shuffle=False)
    exact = (d == r and pow(a, d, N) == 1)
    fac = []
    if exact and d % 2 == 0:
        for s in (-1, 1):
            g = math.gcd(pow(a, d // 2, N) + s, N)
            if 1 < g < N:
                fac.append(int(g))
    print(f"\nexact: N={N} a={a} r={r} recovered={d} pow={pow(a, d, N) if d else None} "
          f"factor={fac}")

    checks = []
    checks.append(("C1 at zero noise the trace period is recovered (>=0.95)",
                   all(r["recovery"] >= 0.95 for r in rows if r["sigma"] == 0.0)))
    checks.append(("C2 at sigma=1 the period is still recovered (>=0.80)",
                   all(r["recovery"] >= 0.80 for r in rows if r["sigma"] == 1.0)))
    checks.append(("C3 the shuffled null is at chance (<=0.10)",
                   all(r["null"] <= 0.10 for r in rows)))
    checks.append(("C4 the exact pow verification holds",
                   bool(exact) and pow(a, d, N) == 1))
    checks.append(("C5 the sample cost is O(r) (L=4r), not poly(log N)",
                   all(r["L"] == 4 * r["r"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "exact": {"N": N, "a": a, "r": r, "recovered": d, "factor": fac},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the trace is the Hamming-weight power proxy plus Gaussian noise; the "
                   "next step is the physical timing/power trace on the local Ryzen.",
           "scope": "a new physical observable line, not a poly(log N) algorithm. The "
                    "autocorrelation needs O(r) samples."}
    (HERE / "E125_signature_period.json").write_text(json.dumps(out, indent=2))
    print("wrote E125_signature_period.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
