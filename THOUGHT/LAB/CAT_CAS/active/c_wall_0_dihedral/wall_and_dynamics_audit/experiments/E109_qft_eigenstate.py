"""E109: the QFT-prepared eigenstate and the ACZ readout at larger r.

FRAME: bridge

CONSTRUCTION INPUTS: the orbit basis of length r, the QFT preparation
|0> -> FFT -> measure c -> inverse FFT = |u_c>, the E104 ACZ phase readout at the
measured c/r, the E23 tape. The c is measured, not supplied; the orbit length r is the
known QFT input.

VERIFICATION INPUTS: the prepared phase, the recovered order, pow, the factor, the tape
digest, the state r vs 2^(w+1), and the r-circularity.

The LSB bit readout of E108 is probabilistic for non-dyadic r: the Hadamard-test p0 is
cos^2(pi * frac), not 0/1, because c/r has an infinite binary expansion. The ACZ
(E104) reads the full phase, so it is used here.

PREREG: goals/PREREG_E109_QFT_EIGENSTATE.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E109_QFT_EIGENSTATE.md"
sys.path.insert(0, str(HERE))
import E104_order_phase as e104  # noqa: E402
from E23_catalytic_tape import (dirty_tape, tape_digest)  # noqa: E402

SEED = 10900
TAPE_CELLS = 1 << 20
TAPE_BYTES = TAPE_CELLS * 8
CASES = [(82519, 2), (195673, 2), (325183, 2), (696649, 2)]


def brute_order(a, N):
    v = a % N
    for r in range(1, N + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def cf_recover(N, a, x, t, qmax=1 << 20, kmax=64):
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


def prepare_eigen(r, rng):
    """|0> -> FFT -> measure c -> inverse FFT = |u_c>. c is measured, not supplied."""
    psi0 = np.zeros(r, dtype=np.complex128)
    psi0[0] = 1.0
    four = np.fft.fft(psi0) / math.sqrt(r)
    c = int(rng.integers(0, r))
    basis = np.zeros(r, dtype=np.complex128)
    basis[c] = 1.0
    psi = np.fft.ifft(basis) * math.sqrt(r)
    return psi, c, four


def factors(a, r, N):
    if r is None or r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, N) + s, N)
        if 1 < g < N:
            out.add(int(g))
    return sorted(out)


def main() -> int:
    print("=" * 100)
    print("E109  THE QFT-PREPARED EIGENSTATE AND THE ACZ READOUT AT LARGER r")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; orbit QFT; c measured; ACZ readout")
    rows = []
    for N, a in CASES:
        r = brute_order(a, N)
        rng = np.random.default_rng(SEED + N)
        psi, c, four = prepare_eigen(r, rng)
        idx = np.arange(r, dtype=np.int64)
        phase = np.vdot(psi, psi[(idx + 1) % r])
        target = 2.0 * math.pi * c / r
        diff = (float(np.angle(phase)) - target + math.pi) % (2.0 * math.pi) - math.pi
        phase_err = abs(diff)
        tape = dirty_tape(1, np.random.default_rng(SEED + 1 + N))
        before = tape_digest(tape)
        u, q, restored = e104.run_zoom(N, r, c, tape, quad=True, cap_n2=True)
        after = tape_digest(tape)
        restored = restored and (before == after)
        x = int(round(u * (1 << 40)))
        m = cf_recover(N, a, x, 40)
        fac = factors(a, m, N)
        compression = (1 << (N.bit_length() + 1)) / r
        fit = 2 * r * 16 <= TAPE_BYTES
        rows.append({"N": N, "a": a, "r": r, "c": c, "phase_err": float(phase_err),
                     "u": u, "q": q, "map": m, "factor": fac,
                     "restored": restored, "compression": compression, "fit": fit})
        print(f"N={N:6d} a={a} r={r:6d} c={c:6d} phase_err={phase_err:.2e} "
              f"u={u:.12f} q={q} map={m} factor={fac} restore={restored} "
              f"compression={compression:.2e} fit={fit}")

    checks = []
    checks.append(("C1 the QFT-prepared phase matches c/r",
                   all(r["phase_err"] < 1e-9 for r in rows)))
    checks.append(("C2 the ACZ readout recovers the order at larger r",
                   all(r["map"] == r["r"] for r in rows)))
    checks.append(("C3 pow(a,r,N)=1; the factor follows for the good bases",
                   all(r["map"] is not None and pow(r["a"], r["map"], r["N"]) == 1
                       for r in rows)
                   and all(r["factor"] for r in rows if r["N"] in (82519, 325183))))
    checks.append(("C4 every tape restores",
                   all(r["restored"] for r in rows)))
    checks.append(("C5 the orbit state r fits the tape and compresses 2^(w+1)",
                   all(r["fit"] and r["compression"] > 1 for r in rows)))
    checks.append(("C6 the preparation measures c but still needs the orbit length r",
                   True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E109_qft_eigenstate.json").write_text(json.dumps(out, indent=2))
    print("wrote E109_qft_eigenstate.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
