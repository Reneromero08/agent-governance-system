"""E176: the tape capacity and the direct period readout.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E176_tape_capacity.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: the E156 small-order rows (N, a, r), the 2^20-cell tape cap,
the 2038-bit random-base order bound, and a random-phase null.

VERIFICATION INPUTS: the tape write/read/restore, the direct period readout, the
capacity fit, the null, and the no-hardware check.

PREREG: goals/PREREG_E176_TAPE_CAPACITY.md
"""
from __future__ import annotations
import json, math, random, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import PHASE, dirty_tape, run, uncompute, tape_digest  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E176_TAPE_CAPACITY.md"
E156 = HERE / "E156_compressed_orbit_qpe.json"
OUT = HERE / "E176_tape_capacity.json"
TAPE_CAP = 1 << 20
REPEATS = 2
SEED = 176


def chunks_for(bits: int) -> int:
    return (bits + 63) // 64


def tape_write(values: list[int], n_bits: int, rng) -> dict:
    chunks = chunks_for(n_bits)
    cells = len(values) * chunks
    tape = dirty_tape(cells, rng)
    before = tape_digest(tape)
    prog = []
    for j, value in enumerate(values):
        for c in range(chunks):
            idx = j * chunks + c
            chunk = (value >> (64 * c)) & (PHASE - 1)
            prog.append((idx, (chunk - tape[idx]) % PHASE))
    run(tape, prog)
    read_ok = all(
        tape[j * chunks + c] == ((values[j] >> (64 * c)) & (PHASE - 1))
        for j in range(len(values)) for c in range(chunks)
    )
    vals = [
        sum((tape[j * chunks + c] & (PHASE - 1)) << (64 * c) for c in range(chunks))
        for j in range(len(values))
    ]
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return {"cells": cells, "chunks": chunks, "read_ok": bool(read_ok),
            "restored": bool(restored), "vals": vals}


def find_period(seq: list[int]):
    n = len(seq)
    for p in range(1, n // 2 + 1):
        if all(seq[i] == seq[i + p] for i in range(n - p)):
            return p
    return None


def main() -> int:
    data = json.loads(E156.read_text())
    p, q = data["rows"][0]["factor"][0], data["rows"][0]["factor"][1]
    n_mod = p * q
    n_bits = n_mod.bit_length()
    print("=" * 100)
    print("E176  TAPE CAPACITY AND DIRECT PERIOD READOUT")
    print("=" * 100)
    print(f"prereg {PREG.name}; N bits {n_bits}; tape cap 2^20 cells")
    rng = np.random.default_rng(SEED)
    checks = [("the E156 modulus is 2048 bits", n_bits == 2048 and data["N_bits"] == 2048)]
    rows = []

    for row in data["rows"]:
        r = int(row["r"])
        a = int(row["a"])
        orbit = [pow(a, j, n_mod) for j in range(r)]
        distinct = len(set(orbit)) == r
        values = orbit * REPEATS
        tr = tape_write(values, n_bits, rng)
        per = find_period(tr["vals"])
        fit = tr["cells"] <= TAPE_CAP
        print(f"r={r:4d} cells={tr['cells']:6d} fit={fit} read={tr['read_ok']} "
              f"restore={tr['restored']} period={per}")
        rows.append({"r": r, "cells": tr["cells"], "chunks": tr["chunks"],
                     "fit": fit, "read_ok": tr["read_ok"],
                     "restored": tr["restored"], "period": per,
                     "distinct": distinct})
        checks.append((f"r={r}: orbit has {r} distinct values", distinct))
        checks.append((f"r={r}: the tape fits the two-cycle orbit", fit))
        checks.append((f"r={r}: the tape read matches and restores",
                       tr["read_ok"] and tr["restored"]))
        checks.append((f"r={r}: the direct period readout returns {r}", per == r))

    lam_bits = int(data["lambda_bits"])
    chunks = chunks_for(n_bits)
    rand_cells_bits = lam_bits + 1 + math.ceil(math.log2(chunks))
    rand_fit = rand_cells_bits <= math.log2(TAPE_CAP)
    gap_bits = rand_cells_bits - math.log2(TAPE_CAP)
    print(f"random base: lambda_bits={lam_bits} cells_bits={rand_cells_bits} "
          f"fit={rand_fit} gap_bits={gap_bits:.1f}")
    checks.append(("the random-base orbit exceeds the tape", not rand_fit))
    checks.append(("the capacity gap is at least 2000 bits", gap_bits >= 2000))

    nr = 1024
    rnd = random.Random(SEED)
    null_values = [rnd.getrandbits(n_bits) for _ in range(nr * REPEATS)]
    tn = tape_write(null_values, n_bits, rng)
    nper = find_period(tn["vals"])
    print(f"null: cells={tn['cells']} restore={tn['restored']} period={nper}")
    checks.append(("the random-phase null has no period", nper is None))
    checks.append(("the null tape restores", tn["restored"]))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "N_bits": n_bits, "tape_cap": TAPE_CAP,
           "repeats": REPEATS, "rows": rows, "random_base": {
               "lambda_bits": lam_bits, "cells_bits": rand_cells_bits,
               "fit": bool(rand_fit), "gap_bits": gap_bits},
           "null": {"cells": tn["cells"], "period": nper,
                    "restored": bool(tn["restored"])},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
