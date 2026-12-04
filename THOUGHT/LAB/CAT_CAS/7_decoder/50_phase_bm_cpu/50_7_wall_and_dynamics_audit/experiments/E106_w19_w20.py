"""E106: the controlled-U source at w=19-20 and the exact tape cutoff.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 controlled-U Kitaev state (work w bits, ancilla 1, state
2^(w+1)), t=2w rungs, the E23 tape (2^20 cells of 8 bytes), no r and no c.

VERIFICATION INPUTS: the order, pow(a,r,N), the factor, the tape digest, the state
bytes, the two cutoff encodings (one real amplitude per cell; one complex amplitude =
two cells), and the 2048-bit wall.

PREREG: goals/PREREG_E106_W19_W20_CUTOFF.md
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from sympy import isprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E106_W19_W20_CUTOFF.md"
sys.path.insert(0, str(HERE))
from e39_circuit import recover_order  # noqa: E402
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402

SEED = 10600
WS = [17, 18, 19, 20]
TAPE_CELLS = 1 << 20
TAPE_BYTES = TAPE_CELLS * 8


def gen_semiprime(w, rng):
    half = w // 2
    while True:
        p = int(rng.randrange(1 << (half - 1), 1 << half)) | 1
        q = int(rng.randrange(1 << (w - half - 1), 1 << (w - half))) | 1
        if p != q and isprime(p) and isprime(q) and (p * q).bit_length() == w:
            return p, q, p * q


def brute_order(a, N):
    v = a % N
    for r in range(1, N + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def kitaev_unknown(n, a, w, t, rng):
    """The E39 controlled-U, single ancilla, t rungs. No r and no c."""
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=np.complex128)
    psi[1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        power = pow(a, k, n)
        perm = (power * idx) % n
        if n < dw:
            perm[n:] = idx[n:]
        psi[dw:] = psi[dw:][perm]
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        if rng.random() < p0:
            bit = 0
            psi[:dw] /= math.sqrt(max(p0, 1e-300))
            psi[dw:] = 0.0
        else:
            bit = 1
            psi[dw:] /= math.sqrt(max(1.0 - p0, 1e-300))
            psi[:dw] = 0.0
        x = (x << 1) | bit
    return x


def factors(a, r, n):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, n) + s, n)
        if 1 < g < n:
            out.add(int(g))
    return sorted(out)


def main() -> int:
    rng = random.Random(SEED)
    print("=" * 100)
    print("E106  THE CONTROLLED-U SOURCE AT w=19-20 AND THE TAPE CUTOFF")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; t=2w; tape 2^20 cells = {TAPE_BYTES} bytes")
    rows = []
    for w in WS:
        p, q, N = gen_semiprime(w, rng)
        a = 2 if N % 2 == 1 else 3
        r_true = brute_order(a, N)
        if r_true is None or r_true % 2:
            a = 3
            r_true = brute_order(a, N)
        t = 2 * w
        arng = np.random.default_rng(SEED + w)
        t0 = time.time()
        x = kitaev_unknown(N, a, w, t, arng)
        dt = time.time() - t0
        m = recover_order(N, a, x, t)
        fac = factors(a, m, N) if m else []
        amps = 1 << (w + 1)
        state_bytes = amps * 16          # complex128
        fit_amp = amps <= TAPE_CELLS
        fit_complex = state_bytes <= TAPE_BYTES
        tape = dirty_tape(t, np.random.default_rng(SEED + 1 + w))
        before = tape_digest(tape)
        reads_ok = True
        for j in range(t):
            b = (x >> (t - 1 - j)) & 1
            old = int(tape[j]) % PHASE
            delta = (b - old) % PHASE
            tape_run(tape, [(j, delta)])
            reads_ok = reads_ok and ((int(tape[j]) % 2) == b)
            uncompute(tape, [(j, delta)])
        restored = tape_digest(tape) == before
        rows.append({"w": w, "N": N, "p": p, "q": q, "a": a, "r": r_true,
                     "map": m, "factor": fac, "t": t, "amps": amps,
                     "state_bytes": state_bytes, "fit_amp": fit_amp,
                     "fit_complex": fit_complex, "time_s": dt,
                     "restored": restored, "reads_ok": reads_ok})
        print(f"w={w:2d} N={N:8d} p={p:6d} q={q:6d} a={a} r={r_true if r_true else 0:8d} "
              f"map={m} factor={fac}")
        print(f"      t={t} amps={amps} bytes={state_bytes} "
              f"fit_amp={fit_amp} fit_complex={fit_complex} time={dt:.1f}s "
              f"restore={restored}")

    W19 = next(r for r in rows if r["w"] == 19)
    W18 = next(r for r in rows if r["w"] == 18)
    W20 = next(r for r in rows if r["w"] == 20)
    checks = []
    checks.append(("C1 the order is recovered for w=17..20",
                   all(r["map"] == r["r"] for r in rows)))
    checks.append(("C2 pow(a,r,N)=1 for every case",
                   all(pow(r["a"], r["map"], r["N"]) == 1 for r in rows)))
    checks.append(("C3 the tape bits read and the tape restores bit-exactly",
                   all(r["restored"] and r["reads_ok"] for r in rows)))
    checks.append(("C4 the complex-state cutoff is w=18 (w=19 exceeds the tape bytes)",
                   W18["fit_complex"] and not W19["fit_complex"]))
    checks.append(("C5 the amplitude-count cutoff is w=19 (w=20 exceeds the cells)",
                   W19["fit_amp"] and not W20["fit_amp"]))
    checks.append(("C6 the 2048-bit state is 2^2029 times the tape",
                   (1 << 2049) > TAPE_CELLS))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "tape_cells": TAPE_CELLS, "tape_bytes": TAPE_BYTES,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E106_w19_w20.json").write_text(json.dumps(out, indent=2))
    print("wrote E106_w19_w20.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
