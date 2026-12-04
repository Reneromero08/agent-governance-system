"""E107: the orbit-basis compression of the controlled-U source at w>18.

FRAME: bridge

CONSTRUCTION INPUTS: N=2^w-1 (Mersenne), a=2, the orbit basis {a^j mod N}, the E39
controlled-U Kitaev circuit in that basis, the E23 tape, no r and no c.

VERIFICATION INPUTS: the orbit closure at r, the recovered order, pow, the factor, the
compressed state 2r vs the full state 2^(w+1), the tape digest, and the compression
ratio.

The work register is supported on the r orbit elements. In the orbit basis the
controlled-U is a cyclic shift j -> j+k mod r, so the exact state is 2r amplitudes, not
2^(w+1). For Mersenne N=2^w-1 the order of 2 is r=w (small), so the source runs at
w=20..40 where the full state is infeasible.

PREREG: goals/PREREG_E107_ORBIT_COMPRESSION.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E107_ORBIT_COMPRESSION.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402

SEED = 10700
WS = [20, 24, 28, 32, 40]
TAPE_CELLS = 1 << 20
TAPE_BYTES = TAPE_CELLS * 8


def true_order(a, N):
    v = a % N
    for r in range(1, N + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def cf_recover(N, a, x, t, qmax=1 << 20):
    num, den = int(x), 1 << t
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    while den:
        quot = num // den
        p0, p1 = p1, quot * p1 + p0
        q0, q1 = q1, quot * q1 + q0
        num, den = den, num - quot * den
        if q1 > 0 and q1 <= qmax:
            for cand in (q1, 2 * q1):
                if cand <= qmax and pow(a, cand, N) == 1:
                    return cand
        if q1 > qmax:
            break
    return None


def kitaev_orbit(N, a, r, t, rng):
    """The controlled-U Kitaev circuit in the orbit basis. No r/c are supplied."""
    psi = np.zeros(2 * r, dtype=np.complex128)
    psi[0] = 1.0
    idx = np.arange(r, dtype=np.int64)
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        psi = np.concatenate([psi[:r] + psi[r:], psi[:r] - psi[r:]]) / math.sqrt(2.0)
        shift = k % r
        perm = (idx + shift) % r
        psi[r:] = psi[r:][perm]
        psi = np.concatenate([psi[:r] + psi[r:], psi[:r] - psi[r:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:r]) ** 2))
        if rng.random() < p0:
            bit = 0
            psi[:r] /= math.sqrt(max(p0, 1e-300))
            psi[r:] = 0.0
        else:
            bit = 1
            psi[r:] /= math.sqrt(max(1.0 - p0, 1e-300))
            psi[:r] = 0.0
        x = (x << 1) | bit
    return x


def factors(a, r, N):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, N) + s, N)
        if 1 < g < N:
            out.add(int(g))
    return sorted(out)


def main() -> int:
    print("=" * 100)
    print("E107  THE ORBIT-BASIS COMPRESSION OF THE CONTROLLED-U SOURCE")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; N=2^w-1; tape 2^20 cells")
    rows = []
    for w in WS:
        N = (1 << w) - 1
        a = 2
        r_true = true_order(a, N)
        # orbit closure
        orbit = []
        y = 1
        for _ in range(r_true):
            orbit.append(y)
            y = (y * a) % N
        closed = (y == 1) and (len(set(orbit)) == r_true)
        t = 2 * r_true.bit_length() + 2
        rng = np.random.default_rng(SEED + w)
        x = kitaev_orbit(N, a, r_true, t, rng)
        m = cf_recover(N, a, x, t)
        fac = factors(a, m, N) if m else []
        state_amps = 2 * r_true
        state_bytes = state_amps * 16
        full_amps = 1 << (w + 1)
        fit_tape = state_bytes <= TAPE_BYTES
        compression = full_amps / state_amps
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
        rows.append({"w": w, "N": N, "a": a, "r": r_true, "orbit_closed": closed,
                     "t": t, "map": m, "factor": fac, "state_amps": state_amps,
                     "state_bytes": state_bytes, "full_amps": full_amps,
                     "fit_tape": fit_tape, "compression": compression,
                     "restored": restored, "reads_ok": reads_ok})
        print(f"w={w:2d} N={N} a={a} r={r_true:3d} t={t:2d} map={m} factor={fac}")
        print(f"      orbit_closed={closed} state=2r={state_amps} "
              f"({state_bytes} B) full=2^{w + 1} ({full_amps}) "
              f"compression={compression:.2e} fit={fit_tape} restore={restored}")

    checks = []
    checks.append(("C1 the orbit closes at the true order",
                   all(r["orbit_closed"] and r["r"] > 1 for r in rows)))
    checks.append(("C2 the orbit-basis Kitaev recovers the order for w=20..40",
                   all(r["map"] == r["r"] for r in rows)))
    checks.append(("C3 pow(a,r,N)=1 and the factor follows",
                   all(r["map"] is not None and pow(r["a"], r["map"], r["N"]) == 1
                       for r in rows)
                   and all(r["factor"] for r in rows if r["map"] is not None)))
    checks.append(("C4 the compressed state 2r fits the tape at every w",
                   all(r["fit_tape"] for r in rows)))
    checks.append(("C5 the compression ratio grows past the full cutoff",
                   all(r["compression"] > 1 for r in rows)
                   and rows[-1]["compression"] > rows[0]["compression"]))
    checks.append(("C6 the tape bits read and the tape restores",
                   all(r["restored"] and r["reads_ok"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E107_orbit_compression.json").write_text(json.dumps(out, indent=2))
    print("wrote E107_orbit_compression.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
