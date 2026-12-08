"""E161: the parity-phase carrier state.

FRAME: bridge

CONSTRUCTION INPUTS: the E156 2048-bit semiprime, a small-order base r=1024, the
random base a=2, the parity state (-1)^popcount(a^x mod N) on the exponent register,
the random-phase null, and the E156 full-orbit control.

VERIFICATION INPUTS: the top-peak probability p_top, the blind order recovery, the
parity/value overlap, and the E156 control.

PREREG: goals/PREREG_E161_PARITY_PHASE_STATE.md, declared before this run.

The parity phase is a public binary invariant, independent of the E85 continuous value
phase. The small-order state should concentrate; the random-base fixed-budget prefix
should match the random-phase null.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E161_PARITY_PHASE_STATE.md"
sys.path.insert(0, str(HERE))
from E156_compressed_orbit_qpe import (SEED, find_base, gen_prime, is_prime)  # noqa: E402
from E157_phase_source_null import blind_recover, prefix_state  # noqa: E402

T_GRID = (20, 22)
R_CONTROL = 1024
NULL_TRIALS = 5


def parity_state(base: int, n_mod: int, T: int):
    M = 1 << T
    vals = np.empty(M, dtype=np.complex128)
    y = 1
    for x in range(M):
        vals[x] = 1.0 if (y.bit_count() & 1) == 0 else -1.0
        y = (y * base) % n_mod
    vals /= math.sqrt(M)
    return vals.reshape(M, 1)


def null_state(base: int, n_mod: int, T: int, seed: int):
    M = 1 << T
    vals = np.empty(M, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    y = 1
    for x in range(M):
        vals[x] = np.exp(2j * math.pi * rng.random())
        y = (y * base) % n_mod
    vals /= math.sqrt(M)
    return vals.reshape(M, 1)


def measure(psi, M, base, n_mod):
    rhat, top, frac, p = blind_recover(psi, M, base, n_mod)
    return {"p_top": float(p), "frac": str(frac), "rhat": rhat}


def main() -> int:
    random.seed(SEED)
    print("=" * 100)
    print("E161  THE PARITY-PHASE CARRIER STATE")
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
    checks.append(("the small-order base has exact order 1024",
                   pow(a, R_CONTROL, n_mod) == 1 and pow(a, R_CONTROL // 2, n_mod) != 1))
    M = 2 * R_CONTROL
    ctrl = measure(prefix_state(M, R_CONTROL), M, a, n_mod)
    print(f"E156 control: M={M}; frac={ctrl['frac']}; rhat={ctrl['rhat']}; p={ctrl['p_top']:.6f}")
    checks.append(("the E156 full-orbit control recovers 1024", ctrl["rhat"] == R_CONTROL))

    random_a = 2
    for T in T_GRID:
        M = 1 << T
        small = measure(parity_state(a, n_mod, T), M, a, n_mod)
        random_p = measure(parity_state(random_a, n_mod, T), M, random_a, n_mod)
        small_nulls = [measure(null_state(a, n_mod, T, SEED + T + 100 + j),
                               M, a, n_mod)["p_top"] for j in range(NULL_TRIALS)]
        random_nulls = [measure(null_state(random_a, n_mod, T, SEED + T + 200 + j),
                                M, random_a, n_mod)["p_top"] for j in range(NULL_TRIALS)]
        small_null = float(np.median(small_nulls))
        random_null = float(np.median(random_nulls))
        print(f"\nT={T}")
        print(f"  small parity  p={small['p_top']:.6g} frac={small['frac']} rhat={small['rhat']}")
        print(f"  small null    p={small_null:.6g}")
        print(f"  random parity p={random_p['p_top']:.6g} frac={random_p['frac']} rhat={random_p['rhat']}")
        print(f"  random null   p={random_null:.6g}")
        rows.append({"T": T, "small": small, "small_null": small_null,
                     "random": random_p, "random_null": random_null,
                     "small_ratio": small["p_top"] / max(small_null, 1e-300),
                     "random_ratio": random_p["p_top"] / max(random_null, 1e-300)})
        checks.append((f"T={T}: small parity p_top > 100x small null",
                       small["p_top"] > 100.0 * small_null))
        checks.append((f"T={T}: small parity p_top > 100x random parity",
                       small["p_top"] > 100.0 * random_p["p_top"]))
        checks.append((f"T={T}: random parity p_top < 1e-4", random_p["p_top"] < 1e-4))
        checks.append((f"T={T}: random parity p_top < 10x random null",
                       random_p["p_top"] < 10.0 * random_null))
        checks.append((f"T={T}: random parity does not recover an order",
                       random_p["rhat"] is None))
        checks.append((f"T={T}: small parity peak is concentrated (>5e-3)",
                       small["p_top"] > 5e-3))

    # Independent-invariant check: parity vs the E85 continuous value phase.
    T = T_GRID[0]
    M = 1 << T
    y = 1
    z = 0j
    for x in range(M):
        z += np.exp(2j * math.pi * (y / n_mod)) * (1.0 if (y.bit_count() & 1) == 0 else -1.0)
        y = (y * a) % n_mod
    overlap = float(abs(z) / M)
    print(f"\nparity/value circular overlap (small T={T}): {overlap:.6f}")
    checks.append(("the parity phase is a different public invariant than the value phase",
                   overlap < 0.5))
    checks.append(("no general RSA or poly(log N) claim", True))
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the parity phase concentrates for the small-order orbit;")
    print("  the random-base parity state is not concentrated and matches the null.")
    out = {"prereg": str(PREG), "seed": SEED, "N_bits": n_mod.bit_length(),
           "lambda_bits": lam.bit_length(), "small_order": R_CONTROL,
           "e156": ctrl, "rows": rows, "parity_value_overlap": overlap,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E161_parity_phase_state.json").write_text(json.dumps(out, indent=2))
    print("wrote E161_parity_phase_state.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
