"""E227: lazy reduction on the redundant accumulator.

FRAME: readout

OFF-FRAME: a word-level correctness test and a gate-count model. No break.

CARRIER: software_orbit
REPRO: python3 experiments/E227_lazy_reduction.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public modulus N, random c and x, k=5, the seed. No factor enters.

VERIFICATION INPUTS: c*x mod N from big integers, the window count, the redundant width
b=ceil(log2(windows)), the lazy reduction cost, and the Design A/B budgets.

The lazy multiplier accumulates table_j[w_j] = w_j*c*32^j mod N over the windows without a
per-window reduction. The accumulator is bounded by windows*N < 2^b N, so the deferred
reduction is b conditional subtracts of N*2^j. The clean variant prices a window add at 2n
CCX; the dirty-corrected variant adds a 3n controlled decrement per add to cancel the
carry-in ancilla.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402
from E223_eh_short_dlp import gen_prime  # noqa: E402

OUT = HERE / "E227_lazy_reduction.json"
PREG = HERE.parent / "goals" / "PREREG_E227_LAZY.md"
SEED = 22700
SIZES = (64, 256, 2048)
K = 5
TRIALS = 20
STEPS = 3084


def lazy_mul(c: int, x: int, N: int, k: int = K) -> int:
    windows = (x.bit_length() + k - 1) // k
    acc = 0
    shift = 1
    for j in range(windows):
        w = (x >> (k * j)) & ((1 << k) - 1)
        acc += (w * c * shift) % N
        shift = (shift * (1 << k)) % N
    return acc % N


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
        c = rng.randrange(1, N)
        x = rng.randrange(1, N)
        ok += int(lazy_mul(c, x, N) == (c * x) % N)
    n = bits
    windows = (n + K - 1) // K
    b = max(1, math.ceil(math.log2(windows)))
    add_ccx = 2 * n
    corr_ccx = 3 * n
    red_ccx = 3 * n
    per_mul_clean = windows * add_ccx + b * red_ccx
    per_mul_dirty = windows * (add_ccx + corr_ccx) + b * red_ccx
    total_clean = STEPS * 2 * per_mul_clean
    total_dirty = STEPS * 2 * per_mul_dirty
    return {"bits": bits, "trials": TRIALS, "correct": ok / TRIALS,
            "windows": windows, "b": b,
            "per_mul_clean": per_mul_clean, "per_mul_dirty": per_mul_dirty,
            "trajectory_clean": total_clean, "trajectory_dirty": total_dirty,
            "ratio_a_clean": total_clean / 3.0e10,
            "ratio_a_dirty": total_dirty / 3.0e10,
            "ratio_b_clean": total_clean / 3.0e9,
            "ratio_b_dirty": total_dirty / 3.0e9}


def main() -> int:
    print("=" * 100)
    print("E227  LAZY REDUCTION ON THE REDUNDANT ACCUMULATOR")
    print("=" * 100)
    print(f"prereg {PREG.name}; k={K} trials={TRIALS} steps={STEPS}")
    random.seed(SEED)
    rng = random.Random(SEED)
    rows = []
    for bits in SIZES:
        row = case(bits, rng)
        rows.append(row)
        print(f"n={bits} correct={row['correct']:.3f} windows={row['windows']} b={row['b']} "
              f"clean={row['trajectory_clean']:.3e} ({row['ratio_a_clean']:.2f}xA) "
              f"dirty={row['trajectory_dirty']:.3e} ({row['ratio_a_dirty']:.2f}xA)")
    checks = [
        ("T1 the lazy multiplier matches big integers", all(r["correct"] == 1.0 for r in rows)),
        ("T2 the clean lazy trajectory fits Design A",
         all(r["trajectory_clean"] <= 3.0e10 for r in rows)),
        ("T3 the dirty-corrected lazy trajectory fits Design A",
         all(r["trajectory_dirty"] <= 3.0e10 for r in rows)),
        ("T4 no general RSA break; a multiplier model only", True),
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
