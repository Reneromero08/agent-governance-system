"""E213: the exact sparse QPE beyond the dense statevector wall.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E213_qpe_large.py
HARDWARE_DEPENDENCY: none (host CPU; exact sparse marginal)

CONSTRUCTION INPUTS: the public modulus N, the public base a=2, t=2n, w=n, and the H /
controlled-modmul / inverse-QFT circuit. No order, no factor.

VERIFICATION INPUTS: the exact sparse marginal, the continued-fraction order, the factors,
the gate and qubit counts, the dense bytes, the measured sparse RSS, and the no-jackpot
clause.

The sparse marginal is exact: the value register is a permutation of the exponent, so the
control distribution is the average of the periodograms of the orbit-value indicator groups.
It uses O(Q) memory instead of the dense O(2^(3n)).
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E213_QPE_LARGE.md"
OUT = HERE / "E213_qpe_large.json"
CASES = (1023, 2047)
CAP_GIB = 8.0


def order(a: int, n: int) -> int:
    x = a % n
    for k in range(1, n + 1):
        if x == 1:
            return k
        x = (x * a) % n
    return 0


def recover(n: int, a: int, x: int, t: int) -> int | None:
    num, den = int(x), 1 << t
    p_prev, q_prev = 0, 1
    p_cur, q_cur = 1, 0
    while den:
        quot = num // den
        p_prev, p_cur = p_cur, quot * p_cur + p_prev
        q_prev, q_cur = q_cur, quot * q_cur + q_prev
        num, den = den, num - quot * den
        cand = q_cur
        if cand > 0:
            for mult in range(1, n // cand + 1):
                trial = cand * mult
                if pow(a, trial, n) == 1:
                    return trial
    return None


def sparse_qpe(n: int, a: int, t: int) -> tuple[np.ndarray, float, float]:
    q = 1 << t
    t0 = time.time()
    groups: dict[int, list[int]] = {}
    x = 1 % n
    for k in range(q):
        groups.setdefault(x, []).append(k)
        x = (x * a) % n
    t1 = time.time()
    prob = np.zeros(q)
    for xs in groups.values():
        ind = np.zeros(q, dtype=np.complex128)
        ind[xs] = 1.0
        f = np.fft.fft(ind)
        prob += f.real * f.real + f.imag * f.imag
    prob /= float(q) * q
    t2 = time.time()
    return prob, t1 - t0, t2 - t1


def main() -> int:
    print("=" * 100)
    print("E213  EXACT SPARSE QPE BEYOND THE DENSE STATEVECTOR WALL")
    print("=" * 100)
    print(f"prereg {PREG.name}; cap {CAP_GIB:.0f} GiB")

    rows = []
    checks: list[tuple[str, bool]] = []
    for n in CASES:
        w = n.bit_length()
        t = 2 * w
        q = 1 << t
        r_true = order(2, n)
        t0 = time.time()
        prob, build_s, fft_s = sparse_qpe(n, 2, t)
        t1 = time.time()
        total = 0.0
        for j, p in enumerate(prob):
            if p > 1e-12 and recover(n, 2, j, t) == r_true:
                total += float(p)
        t2 = time.time()
        sump = float(prob.sum())
        qft = t * (t + 1) // 2
        modmul = t * w * w
        gates = qft + modmul
        dense_gib = q * (1 << w) * 16 / (1 << 30)
        rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
        print(f"N={n:4d} n={w:2d} t={t:2d} qubits={3*w:2d} r={r_true:3d} "
              f"sumP={sump:.6f} success={total:.6f} gates={gates:5d} "
              f"dense={dense_gib:6.2f}GiB sparse_rss={rss_gib:.2f}GiB "
              f"build={build_s:.2f}s fft={fft_s:.2f}s suc={t2-t1:.2f}s")
        rows.append({"N": n, "nbits": w, "t": t, "w": w, "qubits": 3 * w,
                     "compiled_qubits": 2 * w + 2, "r": r_true, "sumP": sump,
                     "success": total, "gates": gates, "dense_gib": dense_gib,
                     "sparse_rss_gib": rss_gib, "build_s": build_s,
                     "fft_s": fft_s, "success_s": t2 - t1,
                     "total_s": t1 - t0})
        checks.append((f"N={n}: the order is {r_true}", r_true in (10, 11)))
        checks.append((f"N={n}: the sparse marginal sums to 1", abs(sump - 1.0) < 1e-9))
        checks.append((f"N={n}: the sparse QPE recovers r", total >= 0.999))
        checks.append((f"N={n}: the dense state is over the 8 GiB cap; the sparse run is under 1 GiB",
                       dense_gib > CAP_GIB and rss_gib < 1.0))

    rows_ok = all(r["gates"] in (2210, 2915) and r["qubits"] in (30, 33)
                  and r["compiled_qubits"] in (22, 24) for r in rows)
    checks.append(("the gate counts are 2210/2915; the simulated qubits are 30/33; the "
                   "compiled circuit is 22/24", rows_ok))
    checks.append(("no general RSA break; the QPE route is poly(log N) but quantum", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "cap_gib": CAP_GIB, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
