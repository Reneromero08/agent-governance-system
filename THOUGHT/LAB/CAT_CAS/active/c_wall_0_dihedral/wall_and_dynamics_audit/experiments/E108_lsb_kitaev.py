"""E108: the corrected LSB-first Kitaev readout with phase feedback.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 controlled-U, the corrected LSB-first rungs k=2^(j-1), the
feedback phase -2pi L / 2^(t-j+1) where L is the measured lower-bit integer, the E23
tape, and the orbit basis for the compression. No c is supplied to the source.

VERIFICATION INPUTS: the eigenstate bits, the recovered order, pow, the factor, the tape
digest, the state 2^(w+1) or 2r, and the compression.

The E81/E105/E106 readout used k=2^(t-1-j) (MSB-first) with no feedback; the outcome is
the sign of the cosine, not the phase bit. E107 exposed it. This run implements the
LSB-first feedback: for bit b_j, k=2^(j-1) and theta=-2pi L/2^(t-j+1), so
cos(2pi(k phi + theta/2pi)) = (-1)^b_j.

PREREG: goals/PREREG_E108_LSB_KITAEV.md
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E108_LSB_KITAEV.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402

SEED = 10800
TAPE_CELLS = 1 << 20
TAPE_BYTES = TAPE_CELLS * 8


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


def kitaev_orbit(N, a, r, t, rng, eigen_c=None):
    psi = np.zeros(2 * r, dtype=np.complex128)
    if eigen_c is None:
        psi[0] = 1.0
    else:
        for j in range(r):
            psi[j] = np.exp(2j * math.pi * eigen_c * j / r) / math.sqrt(r)
    idx = np.arange(r, dtype=np.int64)
    x = 0
    L = 0
    for j in range(t, 0, -1):
        k = 1 << (j - 1)
        psi = np.concatenate([psi[:r] + psi[r:], psi[:r] - psi[r:]]) / math.sqrt(2.0)
        shift = k % r
        psi[r:] = psi[r:][(idx + shift) % r]
        theta = -2.0 * math.pi * L / (1 << (t - j + 1))
        psi[r:] *= np.exp(1j * theta)
        psi = np.concatenate([psi[:r] + psi[r:], psi[:r] - psi[r:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:r]) ** 2))
        bit = 0 if rng.random() < p0 else 1
        if bit == 0:
            psi[:r] /= math.sqrt(max(p0, 1e-300))
            psi[r:] = 0.0
        else:
            psi[r:] /= math.sqrt(max(1.0 - p0, 1e-300))
            psi[:r] = 0.0
        x |= bit << (t - j)
        L = (bit << (t - j)) | L
    return x


def kitaev_full(N, a, w, t, rng):
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=np.complex128)
    psi[1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    x = 0
    L = 0
    for j in range(t, 0, -1):
        k = 1 << (j - 1)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        power = pow(a, k, N)
        perm = (power * idx) % N
        if N < dw:
            perm[N:] = idx[N:]
        psi[dw:] = psi[dw:][perm]
        theta = -2.0 * math.pi * L / (1 << (t - j + 1))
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
        x |= bit << (t - j)
        L = (bit << (t - j)) | L
    return x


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
        b = (x >> (t - 1 - j)) & 1
        old = int(tape[j]) % PHASE
        delta = (b - old) % PHASE
        tape_run(tape, [(j, delta)])
        ok = ok and ((int(tape[j]) % 2) == b)
        uncompute(tape, [(j, delta)])
    return ok, tape_digest(tape) == before


def main() -> int:
    print("=" * 100)
    print("E108  THE CORRECTED LSB-FIRST KITAEV READOUT")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}")
    rows = []

    # 1. eigenstate validation
    N = 15
    a = 2
    r = brute_order(a, N)
    valid = []
    for c in [1, 2, 3]:
        if math.gcd(c, r) != 1:
            continue
        rng = np.random.default_rng(SEED + c)
        t = 8
        x = kitaev_orbit(N, a, r, t, rng, eigen_c=c)
        u = x / (1 << t)
        ok = abs(u - (1 - c / r)) < 1e-9 or abs(u - c / r) < 1e-9
        valid.append({"c": c, "x": x, "u": u, "ok": ok})
        print(f"eigen c={c} r={r} t={t} x={x} u={u:.4f} ok={ok}")

    # 2. full-state source rerun at w=17..20 (the E106 cases)
    full_cases = [(82519, 2, 17), (195673, 2, 18), (325183, 2, 19), (696649, 2, 20)]
    full_rows = []
    for N2, a2, w in full_cases:
        r2 = brute_order(a2, N2)
        t = 2 * w
        rng = np.random.default_rng(SEED + N2)
        x = kitaev_full(N2, a2, w, t, rng)
        m = cf_recover(N2, a2, x, t)
        fac = factors(a2, m, N2)
        ok, restored = tape_bits(x, t, SEED + 1 + N2)
        amps = 1 << (w + 1)
        full_rows.append({"N": N2, "a": a2, "w": w, "t": t, "r": r2,
                          "map": m, "factor": fac, "tape": ok and restored,
                          "state": amps})
        print(f"full w={w:2d} N={N2:6d} r={r2:6d} t={t} map={m} factor={fac} "
              f"tape={ok and restored} state=2^{w + 1}")

    # 3. orbit compression rerun at w=20..40 (Mersenne)
    orbit_rows = []
    for w in [20, 24, 28, 32, 40]:
        N3 = (1 << w) - 1
        a3 = 2
        r3 = brute_order(a3, N3)
        t = 2 * r3.bit_length() + 2
        rng = np.random.default_rng(SEED + w)
        x = kitaev_orbit(N3, a3, r3, t, rng)
        m = cf_recover(N3, a3, x, t)
        fac = factors(a3, m, N3)
        ok, restored = tape_bits(x, t, SEED + 2 + w)
        state_amps = 2 * r3
        fit = state_amps * 16 <= TAPE_BYTES
        compression = (1 << (w + 1)) / state_amps
        orbit_rows.append({"w": w, "N": N3, "a": a3, "r": r3, "t": t, "map": m,
                           "factor": fac, "state": state_amps, "fit": fit,
                           "compression": compression, "tape": ok and restored})
        print(f"orbit w={w:2d} N={N3} r={r3} t={t} map={m} factor={fac} "
              f"state=2r={state_amps} fit={fit} compression={compression:.2e} "
              f"tape={ok and restored}")

    checks = []
    checks.append(("C1 the eigenstate bits match 1-c/r or c/r",
                   all(v["ok"] for v in valid) and len(valid) >= 2))
    checks.append(("C2 the full-state source recovers the order at w=17..20",
                   all(r["map"] == r["r"] for r in full_rows)))
    checks.append(("C3 the full-state pow and factor follow",
                   all(r["map"] is not None and pow(r["a"], r["map"], r["N"]) == 1
                       for r in full_rows)
                   and all(r["factor"] for r in full_rows if r["N"] in (82519, 325183))))
    checks.append(("C4 the orbit compression recovers the order at w=20..40",
                   all(r["map"] == r["r"] for r in orbit_rows)))
    checks.append(("C5 the orbit pow/factor and the state fit",
                   all(r["map"] is not None and pow(r["a"], r["map"], r["N"]) == 1
                       for r in orbit_rows)
                   and all(r["factor"] for r in orbit_rows)
                   and all(r["fit"] for r in orbit_rows)))
    checks.append(("C6 every tape restores",
                   all(r["tape"] for r in full_rows)
                   and all(r["tape"] for r in orbit_rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "valid": valid,
           "full": full_rows, "orbit": orbit_rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E108_lsb_kitaev.json").write_text(json.dumps(out, indent=2))
    print("wrote E108_lsb_kitaev.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
