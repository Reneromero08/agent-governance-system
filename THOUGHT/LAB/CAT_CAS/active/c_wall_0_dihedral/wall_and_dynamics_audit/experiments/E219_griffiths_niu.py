"""E219: the Griffiths-Niu semi-classical QPE, O(2^n) space.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E219_griffiths_niu.py
HARDWARE_DEPENDENCY: none (host CPU; O(2^n) work register)

CONSTRUCTION INPUTS: the public modulus N, the public base a, t=2n, the shot count S, and
the iterative control bits. No order and no factor enter the construction.

VERIFICATION INPUTS: the true order r, the measured k, the continued-fraction order, the
per-shot success, the uniform-k null, the theoretical 4/pi^2 * phi(r)/r, the O(2^n) space,
and the no-jackpot clause.

PREREG: goals/PREREG_E219_GRIFFITHS_NIU.md

The algorithm is the one the Gemini 4 Neon session supplied: one work register v in C^N, the
controlled-U^(2^j) permutation, the feed-forward phase, the single-qubit measurement, the
post-measurement update, and the continued fraction. The standard 2^(2n) control FFT is
replaced by t sequential measurements; the space drops to O(2^n).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e39_circuit import recover_order  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E219_GRIFFITHS_NIU.md"
OUT = HERE / "E219_griffiths_niu.json"
CASES = (
    (10403, 2, 1000, "42q"),
    (1022117, 2, 500, "60q"),
    (16777207, 2, 100, "72q"),
)
NULL_SHOTS = 1000


def order(a: int, n: int) -> int:
    x = a % n
    for k in range(1, n + 1):
        if x == 1:
            return k
        x = (x * a) % n
    return 0


def totient(m: int) -> int:
    result, x, p = m, m, 2
    while p * p <= x:
        if x % p == 0:
            while x % p == 0:
                x //= p
            result -= result // p
        p += 1 if p == 2 else 2
    if x > 1:
        result -= result // x
    return result


def apply_perm(v: np.ndarray, aj: int, n: int, chunk: int = 1 << 22) -> np.ndarray:
    w = np.empty_like(v)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        y = np.arange(start, end, dtype=np.int64)
        w[(aj * y) % n] = v[start:end]
    return w


def run_shot(n: int, a: int, t: int, rng) -> int:
    v = np.zeros(n, dtype=np.complex128)
    v[1] = 1.0
    bits: list[int] = []
    for s in range(t):
        j = t - 1 - s
        aj = pow(a, 1 << j, n)
        w = apply_perm(v, aj, n)
        phi = 0.0
        for m in range(s):
            phi -= math.pi * bits[m] * (2.0 ** (m - s))
        phase = complex(math.cos(phi), math.sin(phi))
        v0 = 0.5 * (v + phase * w)
        p0 = float(np.vdot(v0, v0).real)
        p0 = min(max(p0, 0.0), 1.0)
        ks = 0 if rng.random() < p0 else 1
        bits.append(ks)
        if ks == 0:
            v = v0 / math.sqrt(max(p0, 1e-300))
        else:
            v = 0.5 * (v - phase * w) / math.sqrt(max(1.0 - p0, 1e-300))
        nrm = float(np.linalg.norm(v))
        if nrm > 0:
            v /= nrm
    k = 0
    for s, b in enumerate(bits):
        if b:
            k |= 1 << s
    return k


def run_case(n: int, a: int, shots: int, label: str, rng) -> dict:
    t = 2 * n
    r_true = order(a, n)
    phi_r = totient(r_true)
    p1 = (4.0 / math.pi ** 2) * (phi_r / r_true)
    p_success = 1.0 - (1.0 - p1) ** shots
    t0 = time.time()
    ok = 0
    for _ in range(shots):
        k = run_shot(n, a, t, rng)
        r_hat = recover_order(n, a, k, t)
        if r_hat == r_true:
            ok += 1
    t1 = time.time()
    nul = 0
    q = 1 << t
    for _ in range(NULL_SHOTS):
        k = int(rng.integers(0, q))
        if recover_order(n, a, k, t) == r_true:
            nul += 1
    t2 = time.time()
    return {
        "label": label, "N": n, "a": a, "nbits": int(n).bit_length(), "t": t,
        "r": r_true, "phi_r": phi_r, "p1": p1, "p_success": p_success,
        "shots": shots, "success": ok / shots,
        "null": nul / NULL_SHOTS, "space_mib": n * 16 * 3 / (1 << 20),
        "time_s": t1 - t0, "null_time_s": t2 - t1,
    }


def main() -> int:
    print("=" * 100)
    print("E219  THE GRIFFITHS-NIU SEMI-CLASSICAL QPE")
    print("=" * 100)
    print(f"prereg {PREG.name}")

    rng = np.random.default_rng(219)
    rows = []
    checks: list[tuple[str, bool]] = []
    for n, a, shots, label in CASES:
        row = run_case(n, a, shots, label, rng)
        rows.append(row)
        print(f"{label} N={n} n={row['nbits']} t={row['t']} r={row['r']} "
              f"phi/r={row['phi_r']/row['r']:.3f} P1={row['p1']:.4f} "
              f"Psucc={row['p_success']:.4f} success={row['success']:.4f} "
              f"null={row['null']:.4f} space={row['space_mib']:.2f}MiB "
              f"time={row['time_s']:.1f}s")
        checks.append((f"{label}: the success is at least 0.9", row["success"] >= 0.9))
        checks.append((f"{label}: the success is at least the single-shot P1",
                       row["success"] >= row["p1"]))
    checks.append(("the uniform-k null is at most 0.05",
                   all(r["null"] <= 0.05 for r in rows)))
    checks.append(("the space is O(2^n): the 60q is under 64 MiB and the 72q under 1 GiB",
                   rows[1]["space_mib"] < 64.0 and rows[2]["space_mib"] < 1024.0))
    checks.append(("no general RSA break; O(n 2^n) is still exponential, not poly(log N)",
                   True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
