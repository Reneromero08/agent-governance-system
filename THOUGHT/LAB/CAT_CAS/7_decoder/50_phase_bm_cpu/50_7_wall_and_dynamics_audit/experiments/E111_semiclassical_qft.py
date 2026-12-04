"""E111: the Griffiths-Niu semiclassical QFT over the w-bit work register.

FRAME: bridge

CONSTRUCTION INPUTS: the work register w bits (state 2^(w+1)), the semiclassical QFT
(k=0..t-1, power 2^(t-1-k), the correction from the lower measured bits), the E39
controlled-U, the E23 tape. No orbit length r and no c are supplied.

VERIFICATION INPUTS: the sampled distribution vs qpe_distribution at small N, the order,
pow, the factor, the tape digest, the state 2^(w+1), and the r>1e5 cases.

PREREG: goals/PREREG_E111_SEMICLASSICAL_QFT.md
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E111_SEMICLASSICAL_QFT.md"
sys.path.insert(0, str(HERE))
from e39_circuit import qpe_distribution  # noqa: E402
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402
from sympy import isprime  # noqa: E402

SEED = 11100
TAPE_CELLS = 1 << 20


def semi_sample(N, a, w, t, rng):
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=np.complex128)
    psi[1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    x = 0
    bits = {}
    for k in range(t):
        power = pow(a, 1 << (t - 1 - k), N)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        perm = (power * idx) % N
        if N < dw:
            perm[N:] = idx[N:]
        psi[dw:] = psi[dw:][perm]
        theta = -math.pi * sum(bits[l] * 2.0 ** (-(k - l)) for l in bits if l < k)
        psi[dw:] *= np.exp(1j * theta)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        bit = 0 if rng.random() < p0 else 1
        if bit == 0:
            psi[:dw] /= math.sqrt(max(p0, 1e-300))
            psi[dw:] = 0.0
        else:
            psi[dw:] /= math.sqrt(max(1.0 - p0, 1e-300))
            psi[:dw] = 0.0
        bits[k] = bit
        x |= bit << k
    return x


def brute_order(a, N):
    v = a % N
    for r in range(1, N + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def cf_recover(N, a, x, t, qmax=1 << 22, kmax=64):
    num, den = int(x), 1 << t
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    while den:
        quot = num // den
        p0, p1 = p1, quot * p1 + p0
        q0, q1 = q1, quot * q1 + q0
        num, den = den, num - quot * den
        if q1 > 0 and q1 <= qmax:
            for mult in range(1, kmax + 1):
                cand = q1 * mult
                if cand > qmax:
                    break
                if pow(a, cand, N) == 1:
                    return cand
        if q1 > qmax:
            break
    return None


def gen_w(N_bits, rng):
    while True:
        p = int(rng.randrange(1 << (N_bits // 2 - 1), 1 << (N_bits // 2))) | 1
        q = int(rng.randrange(1 << (N_bits - N_bits // 2 - 1), 1 << (N_bits - N_bits // 2))) | 1
        if p != q and isprime(p) and isprime(q) and (p * q).bit_length() == N_bits:
            return p, q, p * q


def factors(a, r, N):
    if r is None or r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, N) + s, N)
        if 1 < g < N:
            out.add(int(g))
    return sorted(out)


def tape_bits(x, t, seed):
    tape = dirty_tape(t, np.random.default_rng(seed))
    before = tape_digest(tape)
    ok = True
    for j in range(t):
        b = (x >> j) & 1
        old = int(tape[j]) % PHASE
        delta = (b - old) % PHASE
        tape_run(tape, [(j, delta)])
        ok = ok and ((int(tape[j]) % 2) == b)
        uncompute(tape, [(j, delta)])
    return ok, tape_digest(tape) == before


def main() -> int:
    print("=" * 100)
    print("E111  THE GRIFFITHS-NIU SEMICLASSICAL QFT")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; no r, no c; state 2^(w+1)")
    # 1. distribution validation
    val = []
    for N, a, w, t in [(15, 2, 4, 6), (21, 2, 5, 7), (33, 2, 6, 8)]:
        P = qpe_distribution(N, a, t, w)
        rng = np.random.default_rng(SEED + N)
        M = 20000
        hist = np.zeros(1 << t)
        for _ in range(M):
            hist[semi_sample(N, a, w, t, rng)] += 1
        hist /= M
        tv = 0.5 * float(np.abs(hist - P).sum())
        val.append({"N": N, "w": w, "t": t, "tv": tv})
        print(f"validate N={N} w={w} t={t} TV={tv:.4f}")

    # 2. r>1e5 cases
    rng = random.Random(SEED)
    cases = []
    for w in [21, 22]:
        for _ in range(20):
            p, q, N = gen_w(w, rng)
            found = False
            for a in (2, 3, 5):
                r = brute_order(a, N)
                if r and r > 100000 and r % 2 == 0 and factors(a, r, N):
                    cases.append((N, a, w, r))
                    found = True
                    break
            if found:
                break
    rows = []
    for N, a, w, r in cases:
        t = 2 * w
        rng2 = np.random.default_rng(SEED + N)
        t0 = time.time()
        x = semi_sample(N, a, w, t, rng2)
        dt = time.time() - t0
        m = cf_recover(N, a, x, t)
        fac = factors(a, m, N)
        ok, restored = tape_bits(x, t, SEED + 1 + N)
        state = 1 << (w + 1)
        fit = state <= TAPE_CELLS
        rows.append({"N": N, "a": a, "w": w, "r": r, "t": t, "map": m,
                     "factor": fac, "tape": ok and restored, "state": state,
                     "fit": fit, "time_s": dt})
        print(f"source w={w} N={N} a={a} r={r} t={t} map={m} factor={fac} "
              f"tape={ok and restored} state=2^{w + 1} fit={fit} time={dt:.1f}s")

    checks = []
    checks.append(("C1 the sampled distribution matches qpe_distribution (TV<0.05)",
                   all(v["tv"] < 0.05 for v in val)))
    checks.append(("C2 the source recovers r>1e5 at w=21,22",
                   all(r["map"] == r["r"] for r in rows) and len(rows) >= 1))
    checks.append(("C3 pow(a,r,N)=1 and the factor follows",
                   all(r["map"] is not None and pow(r["a"], r["map"], r["N"]) == 1
                       for r in rows)
                   and all(r["factor"] for r in rows)))
    checks.append(("C4 the tape bits read and restore",
                   all(r["tape"] for r in rows)))
    checks.append(("C5 the state 2^(w+1) exceeds the tape at w=21,22",
                   all(not r["fit"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "validation": val, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E111_semiclassical_qft.json").write_text(json.dumps(out, indent=2))
    print("wrote E111_semiclassical_qft.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
