"""E110: the sine bit readout on the eigenstate and the |1> source.

FRAME: bridge

CONSTRUCTION INPUTS: the QFT-prepared eigenstate (r known), the |1> full source
(2^(w+1), no r), the sine bit observable at k=2^j (the phase bit [2^j c/r > 1/2] is the
sign of the sine), the E23 tape.

VERIFICATION INPUTS: the eigenstate bits, the order, the |1> source failure, the tape
digest, and the state/compression.

The cosine Hadamard test reads the sign of cos, not the bit. The sine test (with the
-S-dagger phase) reads [2^j c/r > 1/2]. On a known eigenstate it is exact; on |1>, a
superposition of r eigenstates, the sequential bits do not pin a single c. This tests
whether the simple bit readout can break the r-circularity.

PREREG: goals/PREREG_E110_SINE_BITS.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E110_SINE_BITS.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402

SEED = 11000
TAPE_CELLS = 1 << 20
TAPE_BYTES = TAPE_CELLS * 8
CASES = [(82519, 2, 17), (195673, 2, 18), (325183, 2, 19)]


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
    psi0 = np.zeros(r, dtype=np.complex128)
    psi0[0] = 1.0
    np.fft.fft(psi0)
    c = int(rng.integers(0, r))
    basis = np.zeros(r, dtype=np.complex128)
    basis[c] = 1.0
    return np.fft.ifft(basis) * math.sqrt(r), c


def sine_psi(psi, r, t, rng):
    st = np.zeros(2 * r, dtype=np.complex128)
    st[:r] = psi
    idx = np.arange(r, dtype=np.int64)
    x = 0
    for j in range(t):
        k = 1 << j
        st = np.concatenate([st[:r] + st[r:], st[:r] - st[r:]]) / math.sqrt(2.0)
        st[r:] = st[r:][(idx + (k % r)) % r]
        st[r:] *= -1j
        st = np.concatenate([st[:r] + st[r:], st[:r] - st[r:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(st[:r]) ** 2))
        bit = 0 if rng.random() < p0 else 1
        if bit == 0:
            st[:r] /= math.sqrt(max(p0, 1e-300))
            st[r:] = 0.0
        else:
            st[r:] /= math.sqrt(max(1.0 - p0, 1e-300))
            st[:r] = 0.0
        x = (x << 1) | bit
    return x


def sine_full(N, a, w, t, rng):
    dw = 1 << w
    st = np.zeros(2 * dw, dtype=np.complex128)
    st[1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    x = 0
    for j in range(t):
        k = 1 << j
        st = np.concatenate([st[:dw] + st[dw:], st[:dw] - st[dw:]]) / math.sqrt(2.0)
        power = pow(a, k, N)
        perm = (power * idx) % N
        if N < dw:
            perm[N:] = idx[N:]
        st[dw:] = st[dw:][perm]
        st[dw:] *= -1j
        st = np.concatenate([st[:dw] + st[dw:], st[:dw] - st[dw:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(st[:dw]) ** 2))
        bit = 0 if rng.random() < p0 else 1
        if bit == 0:
            st[:dw] /= math.sqrt(max(p0, 1e-300))
            st[dw:] = 0.0
        else:
            st[dw:] /= math.sqrt(max(1.0 - p0, 1e-300))
            st[:dw] = 0.0
        x = (x << 1) | bit
    return x


def tape_bits(x, t, seed):
    tape = dirty_tape(t, np.random.default_rng(seed))
    before = tape_digest(tape)
    ok = True
    for j in range(t):
        b = (x >> (t - 1 - j)) & 1
        old = int(tape[j]) % PHASE
        delta = (b - old) % PHASE
        tape_run(tape, [(j, delta)])
        ok = ok and ((int(tape[j]) % 2) == b)
        uncompute(tape, [(j, delta)])
    return ok, tape_digest(tape) == before


def main() -> int:
    print("=" * 100)
    print("E110  THE SINE BIT READOUT ON THE EIGENSTATE AND THE |1> SOURCE")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}")
    rows = []
    for N, a, w in CASES:
        r = brute_order(a, N)
        rng = np.random.default_rng(SEED + N)
        psi, c = prepare_eigen(r, rng)
        t = 2 * N.bit_length() + 2
        xe = sine_psi(psi, r, t, rng)
        ue = xe / (1 << t)
        pe = abs(ue - (1 - c / r))
        pe = min(pe, abs(pe - 1.0))
        me = cf_recover(N, a, xe, t)
        xf = sine_full(N, a, w, t, rng)
        mf = cf_recover(N, a, xf, t)
        ok, restored = tape_bits(xe, t, SEED + 1 + N)
        rows.append({"N": N, "a": a, "w": w, "r": r, "c": c, "t": t,
                     "eigen_phase_err": float(pe), "eigen_map": me,
                     "full_map": mf, "tape": ok and restored,
                     "state": 2 * r, "compression": (1 << (w + 1)) / r})
        print(f"N={N:6d} w={w} r={r:6d} c={c:6d} t={t} eigen_phase_err={pe:.2e} "
              f"eigen_map={me} full_map={mf} tape={ok and restored} "
              f"state=2r={2 * r} compression={(1 << (w + 1)) / r:.2e}")

    checks = []
    checks.append(("C1 the sine bits match the eigenstate phase",
                   all(r["eigen_phase_err"] < 1e-6 for r in rows)))
    checks.append(("C2 the sine readout recovers the order on the eigenstate",
                   all(r["eigen_map"] == r["r"] for r in rows)))
    checks.append(("C3 the |1> source still fails (the r-circularity is not broken)",
                   all(r["full_map"] != r["r"] for r in rows)))
    checks.append(("C4 the tape restores",
                   all(r["tape"] for r in rows)))
    checks.append(("C5 the eigenstate 2r fits and compresses 2^(w+1)",
                   all(r["state"] * 16 <= TAPE_BYTES and r["compression"] > 1
                       for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E110_sine_bits.json").write_text(json.dumps(out, indent=2))
    print("wrote E110_sine_bits.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
