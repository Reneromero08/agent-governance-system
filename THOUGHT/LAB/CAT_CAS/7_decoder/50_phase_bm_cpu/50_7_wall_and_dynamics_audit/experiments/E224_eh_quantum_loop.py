"""E224: the two-phase Griffiths-Niu quantum loop for the short DLP.

FRAME: readout

OFF-FRAME: a small statevector simulation. It factors small semiprimes and measures a
success rate; it does not claim a break.

CARRIER: software_orbit
REPRO: python3 experiments/E224_eh_quantum_loop.py
HARDWARE_DEPENDENCY: none (host CPU, numpy complex128)

CONSTRUCTION INPUTS: the public semiprime N, a random base g, g2=g^2 mod N,
x=g2^((N-1)/2) mod N, m=n/2, l=m+delta, the GN feedback phases, and the seed. No factor
enters the loop.

VERIFICATION INPUTS: the true short logarithm d=(p+q-2)/2, the measured (j,k), the corner
CVP result, the factor check, and the uniform null.

The work register stays a pure state of N amplitudes: the control qubit is measured one bit
at a time, and the work register is projected onto the measured branch. Phase 1 applies
g2^(2^j) for j = T1-1..0; phase 2 resets the phase history and applies x^(-2^j) for
j = T2-1..0. The feedback phase follows the Griffiths-Niu sum
omega_s = -pi * sum_{u<s} bit[u] * 2^(u-s).
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402
from E223_eh_short_dlp import cvp_2d  # noqa: E402

OUT = HERE / os.environ.get("E224_OUT", "E224_eh_quantum_loop.json")
PREG = HERE.parent / "goals" / "PREREG_E224_QUANTUM_LOOP.md"
SEED = 22400
SIZES = (16, 20)
SHOTS = 20
if os.environ.get("E224_SIZES"):
    SIZES = tuple(int(x) for x in os.environ["E224_SIZES"].split(","))
if os.environ.get("E224_SHOTS"):
    SHOTS = int(os.environ["E224_SHOTS"])
DELTA = 6


def gn_step(psi: np.ndarray, c: int, omega: float, rng: random.Random):
    N = psi.size
    inv = pow(c, -1, N)
    idx = (np.arange(N, dtype=np.int64) * inv) % N
    u = psi[idx]
    overlap = np.vdot(psi, u)
    p0 = 0.5 * (1.0 + (np.exp(1j * omega) * overlap).real)
    p0 = min(1.0, max(0.0, p0))
    bit = 0 if rng.random() < p0 else 1
    sign = 1.0 if bit == 0 else -1.0
    new = psi + sign * np.exp(1j * omega) * u
    nrm = float(np.linalg.norm(new))
    if nrm < 1e-15:
        return psi, bit, p0
    return new / nrm, bit, p0


def gn_phase(psi: np.ndarray, multipliers: list[int], rng: random.Random):
    bits = []
    for s, c in enumerate(multipliers):
        omega = -math.pi * sum(b * (2.0 ** (u - s)) for u, b in enumerate(bits))
        psi, bit, _ = gn_step(psi, c, omega, rng)
        bits.append(bit)
    return psi, bits


def case(bits: int, rng: random.Random) -> dict:
    N, p, q = qs_gen(bits)
    m = bits // 2
    l = m + DELTA
    t1 = m + l
    t2 = l
    g = rng.randrange(3, N, 2)
    while math.gcd(g, N) != 1:
        g = rng.randrange(3, N, 2)
    g2 = (g * g) % N
    x = pow(g2, (N - 1) // 2, N)
    d = (p + q - 2) // 2
    x_inv = pow(x, -1, N)
    mult1 = [pow(g2, 1 << (t1 - 1 - s), N) for s in range(t1)]
    mult2 = [pow(x_inv, 1 << (t2 - 1 - s), N) for s in range(t2)]
    hit = factor = 0
    t0 = time.time()
    for _ in range(SHOTS):
        psi = np.zeros(N, dtype=np.complex128)
        psi[1] = 1.0
        psi, bits1 = gn_phase(psi, mult1, rng)
        if os.environ.get("E224_RESET_NULL"):
            psi = np.zeros(N, dtype=np.complex128)
            psi[1] = 1.0
        psi, bits2 = gn_phase(psi, mult2, rng)
        j = 0
        for b in reversed(bits1):
            j = (j << 1) | b
        k = 0
        for b in reversed(bits2):
            k = (k << 1) | b
        vy = cvp_2d(j, k, m, l, g2, x, N)
        hit += int(vy == d)
        if vy is not None and vy > 0:
            S = 2 * vy + 2
            disc = S * S - 4 * N
            if disc >= 0:
                rt = math.isqrt(disc)
                if rt * rt == disc and (S + rt) % 2 == 0:
                    a = (S + rt) // 2
                    b = (S - rt) // 2
                    if a * b == N and 1 < a < N:
                        factor += 1
    nul = 0
    for _ in range(5):
        j = rng.randrange(1 << t1)
        k = rng.randrange(1 << t2)
        if cvp_2d(j, k, m, l, g2, x, N) == d:
            nul += 1
    return {"bits": bits, "m": m, "l": l, "t1": t1, "t2": t2,
            "d": d, "hit": hit / SHOTS, "factor": factor / SHOTS,
            "null": nul / 5, "time_s": time.time() - t0,
            "N": N, "factors": [p, q]}


def main() -> int:
    print("=" * 100)
    print("E224  TWO-PHASE GRIFFITHS-NIU QUANTUM LOOP FOR THE SHORT DLP")
    print("=" * 100)
    print(f"prereg {PREG.name}; delta={DELTA} shots={SHOTS}")
    random.seed(SEED)
    rng = random.Random(SEED)
    rows = []
    for bits in SIZES:
        row = case(bits, rng)
        rows.append(row)
        print(f"n={bits} m={row['m']} l={row['l']} hit={row['hit']:.3f} "
              f"factor={row['factor']:.3f} null={row['null']:.3f} "
              f"time={row['time_s']:.1f}s")
    checks = [
        ("T1 the loop recovers the short log", all(r["hit"] >= 0.5 for r in rows)),
        ("T2 the recovered d factors N", all(r["factor"] >= 0.5 for r in rows)),
        ("T3 the uniform null is at most 0.05", all(r["null"] <= 0.05 for r in rows)),
        ("T4 no general RSA break; small-n statevector only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "delta": DELTA, "shots": SHOTS,
           "rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
