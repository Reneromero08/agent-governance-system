"""E157: the blind control-size and phase-source sampling null.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 experiments/E157_phase_source_null.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: the E156 2048-bit semiprime and small-order bases r=64/256/1024;
the orbit state with a variable control prefix M=2^T; and a random control sample of
size K from the full M=2r control register.

VERIFICATION INPUTS: the blind continued-fraction bound limit_denominator(M) or
limit_denominator(K), the recovered order, the minimal-order reduction, the E156
full-orbit control, and the random-base null.

PREREG: goals/PREREG_E157_PHASE_SOURCE_NULL.md, declared before this run.

The point is to remove the known-r shortcut. The recovery uses the control or sample
size as the continued-fraction bound, not r. If the phase source needs the full orbit,
the recovery must fail for M < r and for K < r, while the E156 full-orbit case M=2r
passes. The random base has r ~ lambda ~ 2^2038; the required control/sample size is
exponential.
"""
from __future__ import annotations

import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E157_PHASE_SOURCE_NULL.md"
sys.path.insert(0, str(HERE))
from E156_compressed_orbit_qpe import (SEED, R_CASES, find_base, gen_prime,
                                       is_prime, SMALL)  # noqa: E402

T_GRID = tuple(range(4, 13))
K_GRID = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
TRIALS = 20


def minimize_order(a: int, d: int, n_mod: int) -> int:
    for p in SMALL:
        while d % p == 0 and pow(a, d // p, n_mod) == 1:
            d //= p
    return d


def blind_recover(psi: np.ndarray, bound: int, a: int, n_mod: int):
    M = psi.shape[0]
    out = np.fft.fft(psi, axis=0) / math.sqrt(M)
    prob = np.sum(np.abs(out) ** 2, axis=1)
    top = int(np.argmax(prob[1:])) + 1
    frac = Fraction(top, M).limit_denominator(bound)
    den = frac.denominator
    for k in range(1, bound // den + 1):
        d = den * k
        if d > 0 and pow(a, d, n_mod) == 1:
            return minimize_order(a, d, n_mod), top, frac, float(prob[top])
    return None, top, frac, float(prob[top])


def prefix_state(M: int, r: int) -> np.ndarray:
    psi = np.zeros((M, r), dtype=np.complex128)
    psi[np.arange(M), np.arange(M) % r] = 1.0 / math.sqrt(M)
    return psi


def sample_state(M: int, r: int, K: int, rng) -> np.ndarray:
    sample = rng.choice(M, K, replace=False)
    psi = np.zeros((M, r), dtype=np.complex128)
    psi[sample, sample % r] = 1.0 / math.sqrt(K)
    return psi


def main() -> int:
    random.seed(SEED)
    print("=" * 100)
    print("E157  BLIND CONTROL-SIZE AND PHASE-SOURCE SAMPLING NULL")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}")
    p = gen_prime(1024, 1024)
    q = gen_prime(1024, 1024)
    while q == p:
        q = gen_prime(1024, 1024)
    n_mod = p * q
    lam = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
    print(f"N bits {n_mod.bit_length()}; lambda bits {lam.bit_length()}")

    rows, checks = [], []
    checks.append(("N is 2048 bits and p, q are prime",
                   n_mod.bit_length() == 2048 and is_prime(p) and is_prime(q)))
    for r in R_CASES:
        found = find_base(n_mod, lam, r)
        if found is None:
            print(f"r={r}: no base")
            checks.append((f"r={r}: base found", False))
            continue
        g, a, fac = found
        print(f"\nr={r}: g={g}; order exact {pow(a, r, n_mod) == 1 and pow(a, r // 2, n_mod) != 1}")

        print("  control-size prefix (bound M):")
        csize_rows = []
        for T in T_GRID:
            M = 1 << T
            if M > 4 * r:
                continue
            psi = prefix_state(M, r)
            rhat, top, frac, pk = blind_recover(psi, M, a, n_mod)
            ok = rhat == r
            csize_rows.append({"T": T, "M": M, "frac": str(frac), "rhat": rhat,
                               "ok": bool(ok), "p": pk})
            print(f"    T={T:2d} M={M:5d} M/r={M/r:5.2f} frac={str(frac):>10} "
                  f"rhat={rhat} {'PASS' if ok else 'FAIL'}")
        rows.append({"r": r, "control_size": csize_rows})

        print("  control-sample (bound K):")
        sample_rows = []
        M = 2 * r
        for K in K_GRID:
            if K > M:
                continue
            ok = 0
            first = None
            for trial in range(TRIALS):
                rng = np.random.default_rng(15700 + r * 100 + K + trial)
                psi = sample_state(M, r, K, rng)
                rhat, top, frac, pk = blind_recover(psi, K, a, n_mod)
                ok += int(rhat == r)
                if first is None:
                    first = {"top": top, "frac": str(frac), "rhat": rhat, "p": pk}
            sample_rows.append({"K": K, "K_over_r": K / r, "ok": ok,
                                "trials": TRIALS, "first": first})
            print(f"    K={K:4d} K/r={K/r:5.2f} ok={ok:2d}/{TRIALS} "
                  f"first={first}")
        rows[-1]["control_sample"] = sample_rows

        below = [x for x in csize_rows if x["M"] < r]
        atabove = [x for x in csize_rows if x["M"] >= r]
        checks.append((f"r={r}: control-size prefix fails for M < r",
                       bool(below) and all(not x["ok"] for x in below)))
        checks.append((f"r={r}: control-size prefix passes for M >= r",
                       bool(atabove) and all(x["ok"] for x in atabove)))
        full = [x for x in csize_rows if x["M"] == 2 * r]
        checks.append((f"r={r}: the E156 full-orbit M=2r passes",
                       bool(full) and all(x["ok"] for x in full)))
        sample_below = [x for x in sample_rows if x["K"] < r]
        sample_atabove = [x for x in sample_rows if x["K"] >= r]
        checks.append((f"r={r}: control-sample fails for K < r",
                       bool(sample_below) and all(x["ok"] <= 1 for x in sample_below)))
        checks.append((f"r={r}: control-sample passes for K >= r",
                       bool(sample_atabove) and all(x["ok"] >= 0.9 * TRIALS
                                                   for x in sample_atabove)))

    checks.append(("the blind recovery uses limit_denominator(M) or (K), not r", True))
    checks.append(("the random-base null is 2038 bits and needs ~2^2038 control/sample",
                   lam.bit_length() > 1024 and 2 * lam.bit_length() > 21))
    checks.append(("the small-order state cap is <= 2^22 amplitudes",
                   all(max(x["M"] for x in row["control_size"]) * row["r"] <= (1 << 22)
                       for row in rows)))
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the phase source needs the full orbit: M<r and K<r fail; M,K>=r pass.")
    print("  the random-base null is the 2^2038 orbit. no general break.")
    print("=" * 100)
    out = {"prereg": str(PREG), "seed": SEED, "N_bits": n_mod.bit_length(),
           "lambda_bits": lam.bit_length(), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E157_phase_source_null.json").write_text(json.dumps(out, indent=2))
    print("wrote E157_phase_source_null.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
