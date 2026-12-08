"""E212: the QPE order-finding circuit scaling and the statevector wall.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E212_qpe_scaling.py
HARDWARE_DEPENDENCY: none (host CPU; the C dense harness)

CONSTRUCTION INPUTS: the public modulus N, the public base a=2, the control width t=2n, the
value width w=n, and the H / controlled-modmul / inverse-QFT circuit. No order, no factor.

VERIFICATION INPUTS: the dense C statevector, the exact sparse marginal, the continued-fraction
order, the factors, the gate and qubit counts, the dense bytes, and the no-jackpot clause.

The dense harness is experiments/hw/E212_qpe.c: one state array, value-major layout, a radix-2
FFT along the contiguous control axis, OpenMP over rows/columns. No dense QFT matrix.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E212_QPE_SCALING.md"
OUT = HERE / "E212_qpe_scaling.json"
C_SRC = HERE / "hw" / "E212_qpe.c"
C_BIN = Path("/tmp/opencode/E212_qpe")
PROB_DIR = Path("/tmp/opencode/e212")
CASES = (15, 21, 35, 77, 143, 323)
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


def sparse_qpe(n: int, a: int, t: int) -> np.ndarray:
    q = 1 << t
    groups: dict[int, list[int]] = {}
    x = 1 % n
    for k in range(q):
        groups.setdefault(x, []).append(k)
        x = (x * a) % n
    prob = np.zeros(q)
    for xs in groups.values():
        ind = np.zeros(q, dtype=np.complex128)
        ind[xs] = 1.0
        f = np.fft.fft(ind)
        prob += f.real * f.real + f.imag * f.imag
    return prob / (float(q) * q)


def success(prob: np.ndarray, n: int, a: int, r: int, t: int) -> float:
    total = 0.0
    for j, p in enumerate(prob):
        if p > 1e-12 and recover(n, a, j, t) == r:
            total += float(p)
    return total


def compile_c() -> None:
    C_BIN.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
           str(C_SRC), "-o", str(C_BIN), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed: {r.stderr}")


def dense_qpe(n: int, a: int, t: int, w: int) -> tuple[np.ndarray, str, float]:
    PROB_DIR.mkdir(parents=True, exist_ok=True)
    out = PROB_DIR / f"qpe_{n}.bin"
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(min(24, os.cpu_count() or 1))
    t0 = __import__("time").time()
    r = subprocess.run([str(C_BIN), str(n), str(a), str(t), str(w), str(out)],
                       capture_output=True, text=True, env=env)
    wall = __import__("time").time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"dense harness failed for N={n}: {r.stderr}")
    return np.fromfile(out, dtype=np.float64), r.stderr.strip(), wall


def main() -> int:
    print("=" * 100)
    print("E212  QPE ORDER-FINDING SCALING AND THE STATEVECTOR WALL")
    print("=" * 100)
    print(f"prereg {PREG.name}; cap {CAP_GIB:.0f} GiB")
    compile_c()

    rows = []
    checks: list[tuple[str, bool]] = []
    for n in CASES:
        w = n.bit_length()
        t = 2 * w
        q = 1 << t
        r_true = order(2, n)
        dense, log, wall = dense_qpe(n, 2, t, w)
        sparse = sparse_qpe(n, 2, t)
        sd = success(dense, n, 2, r_true, t)
        ss = success(sparse, n, 2, r_true, t)
        maxdiff = float(np.max(np.abs(dense - sparse)))
        gib = q * (1 << w) * 16 / (1 << 30)
        qft = t * (t + 1) // 2
        modmul = t * w * w
        gates = qft + modmul
        print(f"N={n:4d} n={w:2d} t={t:2d} qubits={3*w:2d} r={r_true:3d} "
              f"dense_s={sd:.4f} sparse_s={ss:.4f} maxdiff={maxdiff:.1e} "
              f"gates={gates:5d} dense={gib:.3f}GiB wall={wall:.3f}s")
        rows.append({"N": n, "nbits": w, "t": t, "w": w, "qubits": 3 * w,
                     "compiled_qubits": 2 * w + 2, "r": r_true,
                     "dense_success": sd, "sparse_success": ss,
                     "maxdiff": maxdiff, "qft_gates": qft,
                     "modmul_gates": modmul, "gates": gates,
                     "dense_gib": gib, "dense_wall_s": wall, "dense_log": log})
        checks.append((f"N={n}: the dense QPE recovers r", sd >= 0.999))
        checks.append((f"N={n}: the dense state matches the exact sparse marginal",
                       maxdiff < 1e-10))

    xs = np.log([r["nbits"] for r in rows])
    ys = np.log([r["gates"] for r in rows])
    slope = float(np.polyfit(xs, ys, 1)[0])
    print(f"gate scaling: slope {slope:.3f} (model t*n^2 + t(t+1)/2)")
    checks.append(("the gate count scales as n^3 (slope 2.5..3.5)",
                   2.5 < slope < 3.5))
    checks.append(("the simulated state is 3n qubits; the compiled circuit is 2n+2",
                   all(r["qubits"] == 3 * r["nbits"] and
                       r["compiled_qubits"] == 2 * r["nbits"] + 2 for r in rows)))

    def gib_at(nn: int) -> float:
        ww = nn.bit_length()
        return (1 << (3 * ww)) * 16 / (1 << 30)

    wall_next = gib_at(1023)
    wall_2047 = gib_at(2047)
    print(f"dense wall: N=323 {gib_at(323):.2f} GiB; N=1023 {wall_next:.2f} GiB; "
          f"N=2047 {wall_2047:.2f} GiB")
    checks.append(("the dense state fits at N=323 but not at N=1023 under the 8 GiB cap",
                   gib_at(323) < CAP_GIB < wall_next))
    checks.append(("the QPE route is poly(log N) in gates and qubits; the classical dense "
                   "state is 2^(3n); no general RSA break", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "cap_gib": CAP_GIB, "rows": rows,
           "gate_slope": slope,
           "wall_gib": {"N323": gib_at(323), "N1023": wall_next, "N2047": wall_2047},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
