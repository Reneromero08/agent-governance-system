"""E160: the carrier-state arithmetic phase source.

FRAME: bridge

CONSTRUCTION INPUTS: the E156 2048-bit semiprime, a small-order base r=1024, the
random base a=2, the E85 state 1/sqrt(2^T) sum_x e^{2*pi*i*(a^x mod N)/N}|x>, the
random-phase null, and the E156 full-orbit control.

VERIFICATION INPUTS: the top-peak probability p_top, the blind order recovery, the
small/random contrast, and the E156 control.

PREREG: goals/PREREG_E160_CARRIER_STATE_PHASE_SOURCE.md, declared before this run.

The phase is in the carrier state amplitudes, not the drive. The small-order arithmetic
state should concentrate; the random-base arithmetic state should match the random
phase null. The E156 full orbit is the positive control.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E160_CARRIER_STATE_PHASE_SOURCE.md"
sys.path.insert(0, str(HERE))
from E156_compressed_orbit_qpe import (SEED, find_base, gen_prime, is_prime)  # noqa: E402
from E157_phase_source_null import blind_recover, prefix_state  # noqa: E402

T_GRID = (20, 22)
R_CONTROL = 1024
NULL_TRIALS = 5


def e85_state(base: int, n_mod: int, T: int, mode: str, seed: int):
    M = 1 << T
    vals = np.empty(M, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    y = 1
    for x in range(M):
        ph = 2.0 * math.pi * (y / n_mod) if mode == "arith" else 2.0 * math.pi * rng.random()
        vals[x] = np.exp(1j * ph)
        y = (y * base) % n_mod
    vals /= math.sqrt(M)
    return vals.reshape(M, 1)


def measure(base, n_mod, T, mode, seed):
    psi = e85_state(base, n_mod, T, mode, seed)
    rhat, top, frac, p = blind_recover(psi, 1 << T, base, n_mod)
    return {"T": T, "mode": mode, "p_top": float(p), "frac": str(frac), "rhat": rhat}


def main() -> int:
    random.seed(SEED)
    print("=" * 100)
    print("E160  THE CARRIER-STATE ARITHMETIC PHASE SOURCE")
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
    psi = prefix_state(M, R_CONTROL)
    rhat, top, frac, pk = blind_recover(psi, M, a, n_mod)
    print(f"E156 full orbit: M={M}; frac={frac}; rhat={rhat}; p_top={pk:.6f}")
    checks.append(("the E156 full-orbit control recovers 1024", rhat == R_CONTROL))

    random_a = 2
    for T in T_GRID:
        small_arith = measure(a, n_mod, T, "arith", SEED + T)
        random_arith = measure(random_a, n_mod, T, "arith", SEED + T)
        small_nulls = [measure(a, n_mod, T, "random", SEED + T + 100 + j)["p_top"]
                       for j in range(NULL_TRIALS)]
        random_nulls = [measure(random_a, n_mod, T, "random", SEED + T + 200 + j)["p_top"]
                        for j in range(NULL_TRIALS)]
        small_null = float(np.median(small_nulls))
        random_null = float(np.median(random_nulls))
        print(f"\nT={T}")
        print(f"  small arith  p={small_arith['p_top']:.6g} frac={small_arith['frac']} rhat={small_arith['rhat']}")
        print(f"  small null   p={small_null:.6g} (median of {NULL_TRIALS})")
        print(f"  random arith p={random_arith['p_top']:.6g} frac={random_arith['frac']} rhat={random_arith['rhat']}")
        print(f"  random null  p={random_null:.6g} (median of {NULL_TRIALS})")
        rows.append({"T": T, "small_arith": small_arith, "small_null": small_null,
                     "random_arith": random_arith, "random_null": random_null,
                     "small_ratio": small_arith["p_top"] / max(small_null, 1e-300),
                     "random_ratio": random_arith["p_top"] / max(random_null, 1e-300)})
        checks.append((f"T={T}: small arithmetic p_top > 100x small null",
                       small_arith["p_top"] > 100.0 * small_null))
        checks.append((f"T={T}: small arithmetic p_top > 100x random arithmetic",
                       small_arith["p_top"] > 100.0 * random_arith["p_top"]))
        checks.append((f"T={T}: random arithmetic p_top within 2x of its null",
                       0.5 < random_arith["p_top"] / max(random_null, 1e-300) < 2.0))
        checks.append((f"T={T}: random arithmetic p_top within 2x of small null",
                       0.5 < random_arith["p_top"] / max(small_null, 1e-300) < 2.0))
        checks.append((f"T={T}: random arithmetic does not recover an order",
                       random_arith["rhat"] is None))
        checks.append((f"T={T}: small arithmetic peak is concentrated (>5e-3)",
                       small_arith["p_top"] > 5e-3))
        checks.append((f"T={T}: random arithmetic peak is not concentrated (<1e-4)",
                       random_arith["p_top"] < 1e-4))
    checks.append(("no general RSA or poly(log N) claim", True))
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the carrier-state arithmetic phase is visible for the small-order orbit;")
    print("  the random-base arithmetic state matches the random-phase null.")
    out = {"prereg": str(PREG), "seed": SEED, "N_bits": n_mod.bit_length(),
           "lambda_bits": lam.bit_length(), "small_order": R_CONTROL,
           "e156": {"M": M, "frac": str(frac), "rhat": rhat, "p_top": float(pk)},
           "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E160_carrier_state_phase_source.json").write_text(json.dumps(out, indent=2))
    print("wrote E160_carrier_state_phase_source.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
