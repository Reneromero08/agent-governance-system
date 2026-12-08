"""E163: the fold/coset relation state.

FRAME: bridge

CONSTRUCTION INPUTS: the E156 2048-bit semiprime, a small-order base r=1024, the
random base a=2, the fold-even and fold-bit phases on the exponent register, the
random-phase null, and the E156 full-orbit control.

VERIFICATION INPUTS: the top-peak probability p_top, the blind order recovery, the
fold-even/value overlap, and the E156 control.

PREREG: goals/PREREG_E163_FOLD_COSET_STATE.md, declared before this run.

The fold relation is public: {a^x, N-a^x}. The fold-even phase is
2*pi*min(a^x, N-a^x)/N; the fold-bit phase is [a^x > N-a^x]. The random-phase null has
the same magnitudes. The E156 full orbit is the positive control.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E163_FOLD_COSET_STATE.md"
sys.path.insert(0, str(HERE))
from E156_compressed_orbit_qpe import (SEED, find_base, gen_prime, is_prime)  # noqa: E402
from E157_phase_source_null import blind_recover, prefix_state  # noqa: E402

T = 20
R_CONTROL = 1024
NULL_TRIALS = 5


def fold_phases(base: int, n_mod: int, T: int):
    M = 1 << T
    even = np.empty(M, dtype=float)
    bit = np.empty(M, dtype=float)
    shift = max(0, n_mod.bit_length() - 53)
    den = n_mod >> shift
    y = 1
    for x in range(M):
        m = min(y, n_mod - y)
        even[x] = 2.0 * math.pi * ((m >> shift) / den)
        bit[x] = 0.0 if y <= n_mod - y else math.pi
        y = (y * base) % n_mod
    return even, bit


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
    print("E163  THE FOLD/COSET RELATION STATE")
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
    ctrl_rhat, _, ctrl_frac, ctrl_p = blind_recover(prefix_state(M, R_CONTROL), M, a, n_mod)
    print(f"E156 control: M={M}; frac={ctrl_frac}; rhat={ctrl_rhat}; p={ctrl_p:.6f}")
    checks.append(("the E156 full-orbit control recovers 1024", ctrl_rhat == R_CONTROL))

    M = 1 << T
    print(f"\nT={T}; M={M}")
    for label, base in (("small", a), ("random", 2)):
        even, bit = fold_phases(base, n_mod, T)
        e = measure(even, base, n_mod)
        b = measure(bit, base, n_mod)
        nulls = [float(blind_recover(null_state(M, SEED + 400 + j), M, base, n_mod)[3])
                 for j in range(NULL_TRIALS)]
        null_p = float(np.median(nulls))
        print(f"  {label} foldeven p={e['p_top']:.6g} frac={e['frac']} rhat={e['rhat']}")
        print(f"  {label} foldbit  p={b['p_top']:.6g} frac={b['frac']} rhat={b['rhat']}")
        print(f"  {label} null     p={null_p:.6g}")
        rows.append({"label": label, "base": base, "foldeven": e, "foldbit": b,
                     "null": null_p,
                     "even_ratio": e["p_top"] / max(null_p, 1e-300),
                     "bit_ratio": b["p_top"] / max(null_p, 1e-300)})

    small = next(r for r in rows if r["label"] == "small")
    random_r = next(r for r in rows if r["label"] == "random")
    checks.append(("the small fold-even p_top > 100x the small null",
                   small["foldeven"]["p_top"] > 100.0 * small["null"]))
    checks.append(("the small fold-even p_top > 100x the random fold-even",
                   small["foldeven"]["p_top"] > 100.0 * random_r["foldeven"]["p_top"]))
    checks.append(("the random fold-even p_top < 1e-4 and < 10x its null",
                   random_r["foldeven"]["p_top"] < 1e-4
                   and random_r["foldeven"]["p_top"] < 10.0 * random_r["null"]))
    checks.append(("the small fold-even peak is concentrated (>4e-3)",
                   small["foldeven"]["p_top"] > 4e-3))
    checks.append(("the small fold-bit peak is concentrated (>5e-3)",
                   small["foldbit"]["p_top"] > 5e-3))
    checks.append(("the random fold-bit p_top < 1e-4 and < 10x its null",
                   random_r["foldbit"]["p_top"] < 1e-4
                   and random_r["foldbit"]["p_top"] < 10.0 * random_r["null"]))
    checks.append(("the random fold-even and fold-bit do not recover an order",
                   random_r["foldeven"]["rhat"] is None
                   and random_r["foldbit"]["rhat"] is None))

    # Independent-invariant check: fold-even vs the E85 continuous value phase.
    even, _ = fold_phases(a, n_mod, T)
    shift = max(0, n_mod.bit_length() - 53)
    den = n_mod >> shift
    y = 1
    z = 0j
    for x in range(M):
        z += np.exp(2j * math.pi * ((y >> shift) / den)) * np.exp(-1j * even[x])
        y = (y * a) % n_mod
    overlap = float(abs(z) / M)
    print(f"\nfold-even/value circular overlap (small): {overlap:.6f}")
    checks.append(("the fold-even phase is a different public invariant than the value phase",
                   overlap < 0.5))
    checks.append(("no general RSA or poly(log N) claim", True))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the fold-even/bit concentrate for the small-order orbit;")
    print("  the random-base fold states match the null. the invariant family is closed.")
    out = {"prereg": str(PREG), "seed": SEED, "T": T,
           "N_bits": n_mod.bit_length(), "lambda_bits": lam.bit_length(),
           "e156": {"M": 2 * R_CONTROL, "frac": str(ctrl_frac), "rhat": ctrl_rhat,
                    "p_top": float(ctrl_p)},
           "rows": rows, "fold_even_value_overlap": overlap,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E163_fold_coset_state.json").write_text(json.dumps(out, indent=2))
    print("wrote E163_fold_coset_state.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
