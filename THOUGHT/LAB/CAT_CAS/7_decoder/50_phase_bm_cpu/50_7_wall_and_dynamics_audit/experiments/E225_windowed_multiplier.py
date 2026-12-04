"""E225: the windowed k_m=5 multiplier, correctness and exact CCX bounds.

FRAME: readout

OFF-FRAME: a word-level correctness test and a gate-count model. No break.

CARRIER: software_orbit
REPRO: python3 experiments/E225_windowed_multiplier.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public modulus N, the public multiplier c, the multiplicand x,
the window k=5, and the seed. No factor enters.

VERIFICATION INPUTS: (c*x) mod N from Python big integers, the number of modular additions,
the Cuccaro 2n CCX per addition, and the two doubling models.

The windowed algorithm: table[w] = w*x mod N for w in 0..31 (31 additions), then for each
5-bit window of c from the top: acc = 32*acc mod N, acc += table[w]. The optimistic model
counts the shift as free (n/5 additions); the conservative model counts each doubling as a
modular addition ((k+1)*n/k additions). The true CCX lies between and is set by the shift
circuit.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402
from E223_eh_short_dlp import gen_prime  # noqa: E402

OUT = HERE / "E225_windowed_multiplier.json"
PREG = HERE.parent / "goals" / "PREREG_E225_WINDOWED.md"
SEED = 22500
SIZES = (64, 256, 2048)
K = 5
TRIALS = 20


def windowed_mul(c: int, x: int, N: int, k: int = K) -> int:
    table = [0] * (1 << k)
    for i in range(1, 1 << k):
        table[i] = (table[i - 1] + x) % N
    acc = 0
    windows = (c.bit_length() + k - 1) // k
    for j in range(windows - 1, -1, -1):
        acc = (acc << k) % N
        acc = (acc + table[(c >> (k * j)) & ((1 << k) - 1)]) % N
    return acc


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
    t0 = time.time()
    for _ in range(TRIALS):
        c = rng.randrange(1, N)
        x = rng.randrange(1, N)
        ok += int(windowed_mul(c, x, N) == (c * x) % N)
    n = bits
    windows = (n + K - 1) // K
    table_adds = (1 << K) - 1
    opt_adds = table_adds + windows
    cons_adds = table_adds + windows * (K + 1)
    ccx_per_add = 2 * n
    per_mul_opt = opt_adds * ccx_per_add
    per_mul_cons = cons_adds * ccx_per_add
    steps = 3084
    total_opt = steps * 2 * per_mul_opt
    total_cons = steps * 2 * per_mul_cons
    return {"bits": bits, "trials": TRIALS, "correct": ok / TRIALS,
            "windows": windows, "table_adds": table_adds,
            "adds_optimistic": opt_adds, "adds_conservative": cons_adds,
            "ccx_per_mul_optimistic": per_mul_opt,
            "ccx_per_mul_conservative": per_mul_cons,
            "trajectory_optimistic": total_opt,
            "trajectory_conservative": total_cons,
            "design_a": 3.0e10, "design_b": 3.0e9,
            "ratio_a_optimistic": total_opt / 3.0e10,
            "ratio_a_conservative": total_cons / 3.0e10,
            "time_s": time.time() - t0}


def main() -> int:
    print("=" * 100)
    print("E225  WINDOWED k=5 MULTIPLIER: CORRECTNESS AND CCX BOUNDS")
    print("=" * 100)
    print(f"prereg {PREG.name}; k={K} trials={TRIALS}")
    random.seed(SEED)
    rng = random.Random(SEED)
    rows = []
    for bits in SIZES:
        row = case(bits, rng)
        rows.append(row)
        print(f"n={bits} correct={row['correct']:.3f} windows={row['windows']} "
              f"adds opt/cons={row['adds_optimistic']}/{row['adds_conservative']} "
              f"traj opt={row['trajectory_optimistic']:.3e} "
              f"cons={row['trajectory_conservative']:.3e} "
              f"ratioA opt/cons={row['ratio_a_optimistic']:.2f}/{row['ratio_a_conservative']:.2f}")
    checks = [
        ("T1 the windowed multiplier matches big integers",
         all(r["correct"] == 1.0 for r in rows)),
        ("T2 the optimistic trajectory fits Design A",
         all(r["trajectory_optimistic"] <= 3.0e10 for r in rows)),
        ("T3 the conservative trajectory fits Design A",
         all(r["trajectory_conservative"] <= 3.0e10 for r in rows)),
        ("T4 no general RSA break; a multiplier model only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "k": K, "trials": TRIALS,
           "rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
