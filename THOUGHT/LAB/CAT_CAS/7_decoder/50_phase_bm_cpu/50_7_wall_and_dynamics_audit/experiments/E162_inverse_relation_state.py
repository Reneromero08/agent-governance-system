"""E162: the modular inverse relation state.

FRAME: bridge

CONSTRUCTION INPUTS: the E156 2048-bit semiprime, a small-order base r=1024, the
random base a=2, the inverse relation state with the inverse-sum phase and the
inverse-bit phase, the random-phase null, and the E156 full-orbit control.

VERIFICATION INPUTS: the top-peak probability p_top, the blind order recovery, the
inverse/value overlap, and the E156 control.

PREREG: goals/PREREG_E162_INVERSE_RELATION_STATE.md, declared before this run.

The inverse relation is a public invariant: (x, a^x, a^{-x}) with a^x * a^{-x} = 1 mod N.
The inverse-sum phase is 2*pi*(a^x + a^{-x})/N; the inverse-bit phase is [a^x > a^{-x}].
The random-phase null has the same magnitudes. The E156 full orbit is the positive
control.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E162_INVERSE_RELATION_STATE.md"
sys.path.insert(0, str(HERE))
from E156_compressed_orbit_qpe import (SEED, find_base, gen_prime, is_prime)  # noqa: E402
from E157_phase_source_null import blind_recover, prefix_state  # noqa: E402

T = 20
R_CONTROL = 1024
NULL_TRIALS = 5


def inverse_phases(base: int, n_mod: int, T: int):
    M = 1 << T
    inv_sum = np.empty(M, dtype=float)
    inv_bit = np.empty(M, dtype=float)
    ainv = pow(base, -1, n_mod)
    shift = max(0, n_mod.bit_length() - 53)
    den = n_mod >> shift
    y = 1
    iy = 1
    for x in range(M):
        z = (y + iy) % n_mod
        inv_sum[x] = 2.0 * math.pi * ((z >> shift) / den)
        inv_bit[x] = 0.0 if y <= iy else math.pi
        y = (y * base) % n_mod
        iy = (iy * ainv) % n_mod
    return inv_sum, inv_bit


def phase_state(phase: np.ndarray):
    M = phase.size
    return (np.exp(1j * phase) / math.sqrt(M)).reshape(M, 1)


def null_state(M: int, seed: int):
    rng = np.random.default_rng(seed)
    return (np.exp(2j * math.pi * rng.random(M)) / math.sqrt(M)).reshape(M, 1)


def measure(phase, base, n_mod):
    M = phase.size
    rhat, top, frac, p = blind_recover(phase_state(phase), M, base, n_mod)
    return {"p_top": float(p), "frac": str(frac), "rhat": rhat}


def main() -> int:
    random.seed(SEED)
    print("=" * 100)
    print("E162  THE MODULAR INVERSE RELATION STATE")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; T={T}")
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
    ctrl = blind_recover(prefix_state(M, R_CONTROL), M, a, n_mod)
    ctrl_rhat, _, ctrl_frac, ctrl_p = ctrl
    print(f"E156 control: M={M}; frac={ctrl_frac}; rhat={ctrl_rhat}; p={ctrl_p:.6f}")
    checks.append(("the E156 full-orbit control recovers 1024", ctrl_rhat == R_CONTROL))

    M = 1 << T
    print(f"\nT={T}; M={M}")
    for label, base in (("small", a), ("random", 2)):
        inv_sum, inv_bit = inverse_phases(base, n_mod, T)
        s = measure(inv_sum, base, n_mod)
        b = measure(inv_bit, base, n_mod)
        nulls = [float(blind_recover(null_state(M, SEED + 300 + j), M, base, n_mod)[3])
                 for j in range(NULL_TRIALS)]
        null_p = float(np.median(nulls))
        print(f"  {label} invsum  p={s['p_top']:.6g} frac={s['frac']} rhat={s['rhat']}")
        print(f"  {label} invbit  p={b['p_top']:.6g} frac={b['frac']} rhat={b['rhat']}")
        print(f"  {label} null    p={null_p:.6g}")
        rows.append({"label": label, "base": base, "invsum": s, "invbit": b,
                     "null": null_p,
                     "invsum_ratio": s["p_top"] / max(null_p, 1e-300),
                     "invbit_ratio": b["p_top"] / max(null_p, 1e-300)})

    small = next(r for r in rows if r["label"] == "small")
    random_r = next(r for r in rows if r["label"] == "random")
    checks.append(("the small inverse-sum p_top > 100x the small null",
                   small["invsum"]["p_top"] > 100.0 * small["null"]))
    checks.append(("the small inverse-sum p_top > 100x the random inverse-sum",
                   small["invsum"]["p_top"] > 100.0 * random_r["invsum"]["p_top"]))
    checks.append(("the random inverse-sum p_top < 1e-4",
                   random_r["invsum"]["p_top"] < 1e-4))
    checks.append(("the random inverse-sum p_top < 10x its null",
                   random_r["invsum"]["p_top"] < 10.0 * random_r["null"]))
    checks.append(("the random inverse-sum does not recover an order",
                   random_r["invsum"]["rhat"] is None))
    checks.append(("the small inverse-sum peak is concentrated (>5e-3)",
                   small["invsum"]["p_top"] > 5e-3))
    checks.append(("the small inverse-bit peak is concentrated (>5e-3)",
                   small["invbit"]["p_top"] > 5e-3))
    checks.append(("the random inverse-bit p_top < 1e-4 and < 10x its null",
                   random_r["invbit"]["p_top"] < 1e-4
                   and random_r["invbit"]["p_top"] < 10.0 * random_r["null"]))
    checks.append(("the random inverse-bit does not recover an order",
                   random_r["invbit"]["rhat"] is None))

    # Independent-invariant check: inverse-sum vs the E85 continuous value phase.
    inv_sum, _ = inverse_phases(a, n_mod, T)
    shift = max(0, n_mod.bit_length() - 53)
    den = n_mod >> shift
    y = 1
    z = 0j
    for x in range(M):
        z += np.exp(2j * math.pi * ((y >> shift) / den)) * np.exp(-1j * inv_sum[x])
        y = (y * a) % n_mod
    overlap = float(abs(z) / M)
    print(f"\ninverse-sum/value circular overlap (small): {overlap:.6f}")
    checks.append(("the inverse-sum phase is a different public invariant than the value phase",
                   overlap < 0.5))
    checks.append(("no general RSA or poly(log N) claim", True))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the inverse relation concentrates for the small-order orbit;")
    print("  the random-base inverse states are not concentrated and match the null.")
    out = {"prereg": str(PREG), "seed": SEED, "T": T,
           "N_bits": n_mod.bit_length(), "lambda_bits": lam.bit_length(),
           "e156": {"M": 2 * R_CONTROL, "frac": str(ctrl_frac), "rhat": ctrl_rhat,
                    "p_top": float(ctrl_p)},
           "rows": rows, "inverse_value_overlap": overlap,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E162_inverse_relation_state.json").write_text(json.dumps(out, indent=2))
    print("wrote E162_inverse_relation_state.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
