"""E116: the semiclassical Griffiths-Niu QFT from |1>, no r supplied.

FRAME: bridge

CONSTRUCTION INPUTS: N, a, w, t=2w, the semiclassical QFT (wire q=0..t-1, power
2^(t-1-q), feedback -pi sum b_q' 2^-(q-q'), control reset to |0> after each measurement,
assemble bit q at position q), the E23 tape. No orbit length r, no eigenphase c.

VERIFICATION INPUTS: the sampled distribution vs qpe_distribution at N=15,21,33, the
order, pow, the factor, the tape digest, the state 2^(w+1), the r>1e5 cases.

The two bugs that made E111 fail are fixed here: the control qubit is reset to |0> after
each measurement, and the H after the reset has the + sign.

PREREG: goals/PREREG_E116_SEMICLASSICAL_NO_R.md
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E116_SEMICLASSICAL_NO_R.md"
sys.path.insert(0, str(HERE))
from e39_circuit import qpe_distribution  # noqa: E402
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402
from sympy import isprime, n_order  # noqa: E402

SEED = 11600
TAPE_CELLS = 1 << 20


def semi_sample(N, a, w, t, M, seed):
    """M samples of the t-bit QFT output from the coherent |1> source. No r, no c."""
    rng = np.random.default_rng(seed)
    dw = 1 << w
    psi = np.zeros((M, 2 * dw), dtype=np.complex128)
    psi[:, 1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    bits = np.zeros((M, t), dtype=np.int8)
    for q in range(t):
        pk = t - 1 - q
        power = pow(a, 1 << pk, N)
        perm = (power * idx) % N
        if N < dw:
            perm[N:] = idx[N:]
        low = psi[:, :dw]
        high = psi[:, dw:]
        psi = np.concatenate([low + high, low - high], axis=1) / math.sqrt(2.0)
        low = psi[:, :dw]
        high = psi[:, dw:]
        out = low.copy()
        out[:, perm] = high
        psi = np.concatenate([low, out], axis=1)
        th = np.zeros(M, dtype=float)
        for qp in range(q):
            th += bits[:, qp] * (2.0 ** (-(q - qp)))
        psi[:, dw:] *= np.exp(-1j * math.pi * th)[:, None]
        low = psi[:, :dw]
        high = psi[:, dw:]
        psi = np.concatenate([low + high, low - high], axis=1) / math.sqrt(2.0)
        p0 = np.sum(np.abs(psi[:, :dw]) ** 2, axis=1)
        u = rng.random(M)
        bit = (u >= p0).astype(np.int8)
        low = psi[:, :dw]
        high = psi[:, dw:]
        kept = np.where(bit[:, None] == 0,
                        low / np.sqrt(np.maximum(p0, 1e-300))[:, None],
                        high / np.sqrt(np.maximum(1.0 - p0, 1e-300))[:, None])
        psi = np.concatenate([kept, np.zeros_like(kept)], axis=1)
        bits[:, q] = bit
    x = (bits * (1 << np.arange(t))[None, :]).sum(axis=1)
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


def gen_case(bits, rng, a_list=(2, 3, 5)):
    for _ in range(40):
        p = int(rng.integers(1 << (bits // 2 - 1), 1 << (bits // 2))) | 1
        q = int(rng.integers(1 << (bits - bits // 2 - 1), 1 << (bits - bits // 2))) | 1
        if p == q or not isprime(p) or not isprime(q):
            continue
        N = p * q
        if N.bit_length() != bits:
            continue
        for a in a_list:
            try:
                r = int(n_order(a, N))
            except ValueError:
                continue
            if r > 100000 and r % 2 == 0 and factors(a, r, N):
                return N, a, r
    return None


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
    print("E116  THE SEMICLASSICAL GRIFFITHS-NIU QFT FROM |1>, NO r")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; no r, no c supplied to the sampler")

    val = []
    for N, a, w, t, M in [(15, 2, 4, 8, 20000), (21, 2, 5, 10, 20000),
                          (33, 2, 6, 12, 20000)]:
        P = qpe_distribution(N, a, t, w)
        t0 = time.time()
        x = semi_sample(N, a, w, t, M, SEED + N)
        h = np.bincount(x, minlength=1 << t) / M
        tv = 0.5 * float(np.abs(h - P).sum())
        dt = time.time() - t0
        val.append({"N": N, "a": a, "w": w, "t": t, "tv": tv, "time_s": dt})
        print(f"validate N={N} a={a} w={w} t={t} TV={tv:.4f} time={dt:.1f}s")

    rng = np.random.default_rng(SEED)
    cases = []
    for w in (21, 22):
        got = None
        for _ in range(6):
            got = gen_case(w, rng)
            if got:
                break
        if got:
            cases.append((got[0], got[1], w, got[2]))
    rows = []
    for N, a, w, r in cases:
        t = 2 * w
        M = 4
        t0 = time.time()
        xs = semi_sample(N, a, w, t, M, SEED + N)
        dt = time.time() - t0
        maps = [cf_recover(N, a, int(x), t) for x in xs]
        hit = [i for i, m in enumerate(maps) if m == r]
        fac = factors(a, maps[hit[0]], N) if hit else []
        ok, restored = tape_bits(int(xs[0]), t, SEED + 1 + N)
        state = 1 << (w + 1)
        fit = state <= TAPE_CELLS
        rows.append({"N": N, "a": a, "w": w, "r": r, "t": t, "M": M,
                     "x": [int(x) for x in xs], "maps": maps, "hit": hit,
                     "factor": fac, "tape": bool(ok and restored),
                     "state": state, "fit": bool(fit), "time_s": dt})
        print(f"source w={w} N={N} a={a} r={r} t={t} M={M} hit={hit} "
              f"factor={fac} tape={ok and restored} state=2^{w + 1} fit={fit} "
              f"time={dt:.1f}s")

    checks = []
    checks.append(("C1 the |1> source matches qpe_distribution (TV<0.05)",
                   all(v["tv"] < 0.05 for v in val)))
    checks.append(("C2 the source recovers r>1e5 at w=21,22 without r",
                   len(rows) >= 1 and all(bool(r["hit"]) for r in rows)))
    checks.append(("C3 pow(a,r,N)=1 and the factor follows",
                   all(bool(r["hit"]) and pow(r["a"], r["r"], r["N"]) == 1
                       and bool(r["factor"]) for r in rows)))
    checks.append(("C4 the tape bits read and restore",
                   all(r["tape"] for r in rows)))
    checks.append(("C5 the state 2^(w+1) exceeds the 2^20 tape at w=21,22",
                   all(not r["fit"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "validation": val, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E116_semiclassical_no_r.json").write_text(json.dumps(out, indent=2))
    print("wrote E116_semiclassical_no_r.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
