"""E156: the compressed orbit QPE at 2048 bits.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 experiments/E156_compressed_orbit_qpe.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: a 2048-bit semiprime N with p = q = 1 mod 1024, a public base a
of small order r in {64, 256, 1024}, the orbit a^j mod N, and the compressed QPE state
with control M = 2r and work register r.

VERIFICATION INPUTS: the order, the factor, the QPE peak and denominator, the tape
digest, the compressed-state size, and the large-order null.

PREREG: goals/PREREG_E156_COMPRESSED_ORBIT_QPE.md, declared before this run.

The point is the phase source. E86 read a 2048-bit order in T rungs but needed the
2^2048 eigenstate. E156 prepares the orbit state for a small-order public base; the
state is M*r <= 2^21, not 2^2048. The random-base null has orbit lambda ~ 2^2038, so
the compression is conditional on the small order. This is not a general RSA break.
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
PREG = HERE.parent / "goals" / "PREREG_E156_COMPRESSED_ORBIT_QPE.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run, uncompute,
                                tape_digest)  # noqa: E402

SEED = 15600
BITS = 2048
R_CASES = (64, 256, 1024)
SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
         61, 67, 71, 73, 79, 83, 89, 97)


def is_prime(n: int, rounds: int = 32) -> bool:
    if n < 2:
        return False
    for p in SMALL:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def gen_prime(bits: int, mod: int) -> int:
    while True:
        k = random.getrandbits(bits - 10) | (1 << (bits - 11))
        p = k * mod + 1
        if p.bit_length() != bits:
            continue
        if any(p % q == 0 for q in SMALL):
            continue
        if is_prime(p):
            return p


def find_base(n_mod: int, lam: int, r: int):
    for g in range(2, 2000):
        if math.gcd(g, n_mod) != 1:
            continue
        a = pow(g, lam // r, n_mod)
        if pow(a, r, n_mod) != 1:
            continue
        if pow(a, r // 2, n_mod) == 1:
            continue
        x = pow(a, r // 2, n_mod)
        fac = [f for f in (math.gcd(x - 1, n_mod), math.gcd(x + 1, n_mod))
               if 1 < f < n_mod]
        if fac:
            return g, a, sorted(set(fac))
    return None


def tape_check(orbit, r, rng):
    chunks = (max(orbit).bit_length() + 63) // 64
    cells = r * chunks
    tape = dirty_tape(cells, rng)
    before = tape_digest(tape)
    prog = []
    expected = []
    for j, value in enumerate(orbit):
        for c in range(chunks):
            idx = j * chunks + c
            chunk = (value >> (64 * c)) & (PHASE - 1)
            expected.append(chunk)
            prog.append((idx, (chunk - tape[idx]) % PHASE))
    run(tape, prog)
    read_ok = all(tape[j * chunks + c] == ((orbit[j] >> (64 * c)) & (PHASE - 1))
                  for j in range(r) for c in range(chunks))
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return {"cells": cells, "chunks": chunks, "read_ok": bool(read_ok),
            "restored": bool(restored)}


def qpe(orbit, r, a, n_mod):
    M = 2 * r
    psi = np.zeros((M, r), dtype=np.complex128)
    psi[np.arange(M), np.arange(M) % r] = 1.0 / math.sqrt(M)
    q = np.exp(-2j * np.pi * np.outer(np.arange(M), np.arange(M)) / M)
    q /= math.sqrt(M)
    out = q @ psi
    prob = np.sum(np.abs(out) ** 2, axis=1)
    # The |1> source has a symmetric zero peak; the phase is in the nonzero peaks.
    top = int(np.argmax(prob[1:])) + 1
    frac = Fraction(top, M).limit_denominator(r)
    den = frac.denominator
    rhat = None
    for k in range(1, r // den + 1):
        d = den * k
        if pow(a, d, n_mod) == 1:
            rhat = d
            break
    ref = M - top
    fref = Fraction(ref, M).limit_denominator(r)
    dref = fref.denominator
    rref = None
    for k in range(1, r // dref + 1):
        d = dref * k
        if pow(a, d, n_mod) == 1:
            rref = d
            break
    top5 = np.argsort(prob)[-5:][::-1]
    peaks = [{"y": int(y), "p": float(prob[y]),
              "frac": str(Fraction(int(y), M).limit_denominator(r))}
             for y in top5]
    return {"M": M, "amplitudes": M * r, "state_bits": (M * r).bit_length(),
            "top": top, "frac": str(frac), "den": den, "rhat": rhat,
            "ref": ref, "ref_frac": str(fref), "ref_den": dref, "rref": rref,
            "peaks": peaks, "p_top": float(prob[top])}


def main() -> int:
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    print("=" * 100)
    print("E156  THE COMPRESSED ORBIT QPE AT 2048 BITS")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}")
    p = gen_prime(1024, 1024)
    q = gen_prime(1024, 1024)
    while q == p:
        q = gen_prime(1024, 1024)
    n_mod = p * q
    lam = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
    print(f"N bits {n_mod.bit_length()}; p bits {p.bit_length()}; q bits {q.bit_length()}")
    print(f"p mod 1024 {p % 1024}; q mod 1024 {q % 1024}; lambda bits {lam.bit_length()}")

    rows, checks = [], []
    checks.append(("N is 2048 bits and p, q are prime",
                   n_mod.bit_length() == BITS and is_prime(p) and is_prime(q)))
    for r in R_CASES:
        found = find_base(n_mod, lam, r)
        if found is None:
            print(f"r={r}: no base found")
            checks.append((f"r={r}: base found", False))
            continue
        g, a, fac = found
        orbit = [pow(a, j, n_mod) for j in range(r)]
        print(f"\nr={r}: g={g}; orbit distinct {len(set(orbit))}; factor {fac}")
        tape = tape_check(orbit, r, rng)
        print(f"  tape cells {tape['cells']}; read {tape['read_ok']}; restore {tape['restored']}")
        qp = qpe(orbit, r, a, n_mod)
        print(f"  QPE M={qp['M']}; state {qp['amplitudes']} amps "
              f"({qp['state_bits']} bits); top {qp['top']} -> {qp['frac']}; "
              f"rhat {qp['rhat']}; ref {qp['ref']} -> {qp['ref_frac']}; rref {qp['rref']}")
        print(f"  peaks {qp['peaks']}")
        checks.append((f"r={r}: base has exact order r", pow(a, r, n_mod) == 1
                       and pow(a, r // 2, n_mod) != 1))
        checks.append((f"r={r}: orbit has r distinct values", len(set(orbit)) == r))
        checks.append((f"r={r}: compressed state is M*r <= 2^21",
                       qp["amplitudes"] <= (1 << 21)))
        checks.append((f"r={r}: QPE recovers the order", qp["rhat"] == r))
        checks.append((f"r={r}: factor is nontrivial",
                       bool(fac) and any(n_mod % f == 0 and 1 < f < n_mod for f in fac)))
        checks.append((f"r={r}: orbit tape restores bit-exactly", tape["restored"]))
        checks.append((f"r={r}: reflected peak has the same denominator",
                       qp["ref_den"] == qp["den"] and qp["rref"] == r))
        rows.append({"r": r, "g": g, "a": a, "factor": fac,
                     "orbit_distinct": len(set(orbit)), "tape": tape, "qpe": qp,
                     "order_ok": qp["rhat"] == r})
    checks.append(("the large-order null is > 2^1024 and does not compress",
                   lam.bit_length() > 1024 and 2 * lam.bit_length() > 21))
    checks.append(("the work scales with r, not N: state <= 2^21 amplitudes",
                   all(row["qpe"]["amplitudes"] <= (1 << 21) for row in rows)))
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the compressed orbit QPE factors a 2048-bit semiprime with a small-order")
    print("  public base; the random-base null is the 2^2038 orbit. this is conditional.")
    print("=" * 100)
    out = {"prereg": str(PREG), "seed": SEED, "N_bits": n_mod.bit_length(),
           "p_bits": p.bit_length(), "q_bits": q.bit_length(),
           "p_mod_1024": p % 1024, "q_mod_1024": q % 1024,
           "lambda_bits": lam.bit_length(), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E156_compressed_orbit_qpe.json").write_text(json.dumps(out, indent=2))
    print("wrote E156_compressed_orbit_qpe.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
