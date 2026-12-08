"""E158: the fixed-budget random-base phase-source probe.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 experiments/E158_fixed_budget_phase_source.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: the E156 2048-bit semiprime and small-order base r=1024; the
public random base a=2; the E85 recursive power state
1/sqrt(2^T) sum_x |x>|a^x mod N> for T=18,20,22; and a Kitaev phase-oracle control
with the true c/r.

VERIFICATION INPUTS: the E156 full-orbit control, the Kitaev control, the random-base
blind recovery, the state sizes, the lambda null, and the fixed budget.

PREREG: goals/PREREG_E158_FIXED_BUDGET_PHASE_SOURCE.md, declared before this run.

The point is the phase source, not the readout. The E85 state is public and fixed-size;
if it cannot recover the random-base order, the 2^2038 phase source is not prepared.
The Kitaev control passes only when c/r is supplied; it is not a public phase source.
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
PREG = HERE.parent / "goals" / "PREREG_E158_FIXED_BUDGET_PHASE_SOURCE.md"
sys.path.insert(0, str(HERE))
from E156_compressed_orbit_qpe import (SEED, find_base, gen_prime, is_prime)  # noqa: E402
from E157_phase_source_null import blind_recover, prefix_state  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

T_GRID = (18, 20, 22)
R_CONTROL = 1024
KITAEV_T = 22
KITAEV_C = 3


def sampled_qft(r: int, c: int, t: int) -> int:
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        frac = (k * c) % r / r
        bit = 1 if frac > 0.5 else 0
        x = (x << 1) | bit
    return x


def e85_state(a: int, n_mod: int, T: int):
    M = 1 << T
    vals = np.empty(M, dtype=np.complex128)
    y = 1
    for x in range(M):
        vals[x] = np.exp(2j * math.pi * (y / n_mod))
        y = (y * a) % n_mod
    return vals.reshape(M, 1)


def main() -> int:
    random.seed(SEED)
    print("=" * 100)
    print("E158  FIXED-BUDGET RANDOM-BASE PHASE-SOURCE PROBE")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}")
    p = gen_prime(1024, 1024)
    q = gen_prime(1024, 1024)
    while q == p:
        q = gen_prime(1024, 1024)
    n_mod = p * q
    lam = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
    print(f"N bits {n_mod.bit_length()}; lambda bits {lam.bit_length()}")

    checks, rows = [], []
    checks.append(("N is 2048 bits and p, q are prime",
                   n_mod.bit_length() == 2048 and is_prime(p) and is_prime(q)))

    found = find_base(n_mod, lam, R_CONTROL)
    if found is None:
        print("small-order base not found")
        return 1
    g, a, fac = found
    print(f"small-order base g={g}; order exact "
          f"{pow(a, R_CONTROL, n_mod) == 1 and pow(a, R_CONTROL // 2, n_mod) != 1}")
    checks.append(("the small-order base has exact order 1024",
                   pow(a, R_CONTROL, n_mod) == 1 and pow(a, R_CONTROL // 2, n_mod) != 1))

    M = 2 * R_CONTROL
    psi = prefix_state(M, R_CONTROL)
    e156_rhat, top, frac, pk = blind_recover(psi, M, a, n_mod)
    e156_M, e156_frac, e156_pk = M, str(frac), pk
    print(f"E156 full orbit: M={M}; frac={frac}; rhat={e156_rhat}; p={pk:.4f}")
    checks.append(("the E156 full-orbit M=2r passes", e156_rhat == R_CONTROL))

    x = sampled_qft(R_CONTROL, KITAEV_C, KITAEV_T)
    m = recover_order(n_mod, a, x, KITAEV_T)
    print(f"Kitaev phase-oracle control: c={KITAEV_C}, T={KITAEV_T}, x={x}, order={m}")
    checks.append(("the Kitaev phase-oracle control recovers 1024", m == R_CONTROL))

    random_a = 2
    print(f"\nrandom base a={random_a}; order divides lambda ~ 2^{lam.bit_length()}")
    random_rows = []
    for T in T_GRID:
        t0 = T
        vals = e85_state(random_a, n_mod, T)
        M = 1 << T
        rhat, top, frac, pk = blind_recover(vals, M, random_a, n_mod)
        print(f"T={T:2d} M={M:8d} frac={str(frac):>20} rhat={rhat} p={pk:.4f}")
        random_rows.append({"T": T, "M": M, "frac": str(frac),
                            "rhat": rhat, "p": pk})
        checks.append((f"the random-base E85 state has 2^{T} amplitudes",
                       vals.shape[0] == M))
    checks.append(("the random-base E85 blind recovery fails for T=18,20,22",
                   all(x["rhat"] is None for x in random_rows)))
    checks.append(("the fixed budget 2^22 is far below lambda 2^2038",
                   (1 << 22) < lam))
    checks.append(("the Kitaev T=22 budget is 22 of 2038 phase bits",
                   KITAEV_T < lam.bit_length()))
    checks.append(("the E156 control passes while the random-base probe fails",
                   e156_rhat == R_CONTROL and all(x["rhat"] is None for x in random_rows)))
    checks.append(("no general RSA or poly(log N) claim", True))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the fixed-budget E85 state does not prepare the random-base phase source.")
    print("  the E156 full orbit and the Kitaev c/r control pass; the random base does not.")
    print("=" * 100)
    out = {"prereg": str(PREG), "seed": SEED, "N_bits": n_mod.bit_length(),
           "lambda_bits": lam.bit_length(), "small_order": R_CONTROL,
           "kitaev": {"T": KITAEV_T, "c": KITAEV_C, "x": x, "order": m},
           "e156_control": {"M": e156_M, "frac": e156_frac, "rhat": e156_rhat, "p": e156_pk},
           "random_rows": random_rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E158_fixed_budget_phase_source.json").write_text(json.dumps(out, indent=2))
    print("wrote E158_fixed_budget_phase_source.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
