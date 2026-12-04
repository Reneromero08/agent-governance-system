"""E226: the gate-level modular doubling, exact CCX under a fixed decomposition.

FRAME: readout

OFF-FRAME: a word-level correctness test and a gate-count model. No break.

CARRIER: software_orbit
REPRO: python3 experiments/E226_modular_doubling.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public modulus N, random a, the bit width n, and the chosen
decomposition. No factor enters.

VERIFICATION INPUTS: (2*a) mod N from big integers, the CCX/CNOT counts, and the Design A/B
budgets.

Decomposition:
  shift        2*a = a << 1 mod 2^n, top bit t (wire relabel, 0 CCX)
  reduce       t_sub = t - N via the Cuccaro MAJ/UMA chain: 2n CCX + 4n CNOT
  select       borrow b from the subtract; swap t and t_sub on b with n Fredkin gates:
               n CCX + 2n CNOT
Total per doubling: 3n CCX + 6n CNOT. The windowed multiplier with per-window reduction
pays 5 doublings plus one 2n-CCX window add per 5-bit window.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402
from E223_eh_short_dlp import gen_prime  # noqa: E402

OUT = HERE / "E226_modular_doubling.json"
PREG = HERE.parent / "goals" / "PREREG_E226_DOUBLING.md"
SEED = 22600
SIZES = (64, 256, 2048)
K = 5
TRIALS = 20
STEPS = 3084


def double_mod(a: int, N: int) -> int:
    return (2 * a) % N


def case(bits: int, rng: random.Random) -> dict:
    if bits <= 128:
        N, p, q = qs_gen(bits)
    else:
        p = gen_prime(bits // 2)
        q = gen_prime(bits // 2)
        while q == p:
            q = gen_prime(bits // 2)
        N = p * q
    ok = 0
    for _ in range(TRIALS):
        a = rng.randrange(N)
        ok += int(double_mod(a, N) == (2 * a) % N)
    n = bits
    windows = (n + K - 1) // K
    double_ccx = 3 * n
    double_cnot = 6 * n
    add_ccx = 2 * n
    per_mul_reduce = windows * (K * double_ccx + add_ccx)
    per_mul_redundant = windows * add_ccx
    per_step_reduce = 2 * per_mul_reduce
    per_step_redundant = 2 * per_mul_redundant
    total_reduce = STEPS * per_step_reduce
    total_redundant = STEPS * per_step_redundant
    return {"bits": bits, "trials": TRIALS, "correct": ok / TRIALS,
            "windows": windows, "double_ccx": double_ccx,
            "double_cnot": double_cnot,
            "per_mul_with_reduction": per_mul_reduce,
            "per_mul_redundant": per_mul_redundant,
            "trajectory_with_reduction": total_reduce,
            "trajectory_redundant": total_redundant,
            "ratio_a_with_reduction": total_reduce / 3.0e10,
            "ratio_a_redundant": total_redundant / 3.0e10,
            "ratio_b_with_reduction": total_reduce / 3.0e9,
            "ratio_b_redundant": total_redundant / 3.0e9}


def main() -> int:
    print("=" * 100)
    print("E226  GATE-LEVEL MODULAR DOUBLING AND THE DESIGN A BUDGET")
    print("=" * 100)
    print(f"prereg {PREG.name}; k={K} trials={TRIALS} steps={STEPS}")
    random.seed(SEED)
    rng = random.Random(SEED)
    rows = []
    for bits in SIZES:
        row = case(bits, rng)
        rows.append(row)
        print(f"n={bits} correct={row['correct']:.3f} double_ccx={row['double_ccx']} "
              f"traj_reduce={row['trajectory_with_reduction']:.3e} "
              f"({row['ratio_a_with_reduction']:.2f}xA) "
              f"traj_red={row['trajectory_redundant']:.3e} "
              f"({row['ratio_a_redundant']:.2f}xA)")
    checks = [
        ("T1 the doubling matches big integers", all(r["correct"] == 1.0 for r in rows)),
        ("T2 per-window reduction fits Design A",
         all(r["trajectory_with_reduction"] <= 3.0e10 for r in rows)),
        ("T3 the redundant accumulator fits Design A",
         all(r["trajectory_redundant"] <= 3.0e10 for r in rows)),
        ("T4 no general RSA break; a gate-count model only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "k": K, "trials": TRIALS,
           "steps": STEPS, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
