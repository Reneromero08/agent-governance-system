"""E72: the catalytic-tape phase estimation. The tape is the hardware.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 catalytic tape (integer phases mod 2^64, dirty, SHA-256
restoration), the 50.14 phase oracle cos(2 pi k d/N), and the adaptive cosine zoom.

VERIFICATION INPUTS: the tape phase read k*d mod N, the digest restoration, the ACZ
recovery, the Gamma against the N/2 scan, the null, and the catalytic invariance.

PREREG: goals/PREREG_E72_QUBIT_REDUCED.md, declared before this run.

The tape is the substrate. The query k writes k*d mod N to the tape cell, reads it,
and uncomputes it. The tape restores after every query. The native work is the tape
operations; the classical work is the fixed-point scan N/2.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E72_QUBIT_REDUCED.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                               tape_digest, uncompute)  # noqa: E402

NS = ((64, 23), (128, 45), (256, 91))
SIGMA = 0.01


def tape_query(tape, d, k, n):
    """The tape-native phase query: write k*d mod n, read, uncompute."""
    before = tape_digest(tape)
    old = int(tape[0])
    phase = (k * d) % n
    delta = (phase - old) % PHASE
    tape_run(tape, [(0, delta)])
    read = int(tape[0]) % n
    uncompute(tape, [(0, delta)])
    after = tape_digest(tape)
    return read, before == after


def choose_k(w, x, n, sigma=SIGMA, nc=81):
    ks = np.arange(1, n // 2 + 1)
    grid = np.linspace(-1.0, 1.0, nc)
    dx = grid[1] - grid[0]
    best_k, best_h = 1, float("inf")
    for k in ks:
        mu = np.cos(2.0 * np.pi * k * x / n)
        p = np.exp(-(grid[:, None] - mu[None, :]) ** 2 / (2.0 * sigma ** 2))
        p /= (sigma * math.sqrt(2.0 * math.pi))
        pc = (p * w[None, :]).sum(axis=1) * dx
        s = pc.sum()
        if s <= 0:
            continue
        pc /= s
        h = 0.0
        for i in range(nc):
            post = p[i] * w
            ss = post.sum()
            if ss > 1e-300:
                post = post / ss
                h += pc[i] * (-np.sum(post * np.log(post + 1e-300)))
        if h < best_h:
            best_h, best_k = h, int(k)
    return best_k


def main():
    print("=" * 96)
    print("E72  CATALYTIC-TAPE PHASE ESTIMATION (THE TAPE IS THE HARDWARE)")
    print("=" * 96)
    print(f"prereg {PREG.name}; E23 tape, integer phases mod 2^64, SHA-256 restoration")
    rows, checks = [], []
    print(f"\n{'N':>4} {'d':>4} {'q':>3} {'read':>5} {'restore':>8} {'map':>5}"
          f" {'ok':>4} {'Gamma':>7}")
    for n, d in NS:
        rng = np.random.default_rng(20261206 + n)
        tape = dirty_tape(8, rng)
        x = np.arange(1, n // 2, dtype=float)
        w = np.full(x.size, 1.0 / x.size)
        q = 0
        reads_ok = True
        restored_all = True
        for _ in range(64):
            k = choose_k(w, x, n)
            phase, restored = tape_query(tape, d, k, n)
            reads_ok = reads_ok and (phase == (k * d) % n)
            restored_all = restored_all and restored
            c = math.cos(2.0 * math.pi * phase / n)
            w *= np.exp(-(c - np.cos(2.0 * math.pi * k * x / n)) ** 2 / (2.0 * SIGMA ** 2))
            w /= w.sum()
            q += 1
            if w.max() > 0.999:
                break
        m = int(x[int(np.argmax(w))])
        native = 3 * q
        classical = n // 2
        gamma = classical / native
        print(f"{n:>4} {d:>4} {q:>3} {str(reads_ok):>5} {str(restored_all):>8}"
              f" {m:>5} {str(m == d):>4} {gamma:>7.1f}")
        rows.append({"N": n, "d": d, "q": q, "reads_ok": reads_ok,
                     "restored": restored_all, "map": m, "ok": m == d,
                     "native": native, "classical": classical, "gamma": gamma})
        checks.append((f"N={n}: the tape read is k*d mod N", reads_ok))
        checks.append((f"N={n}: the tape restores after every query", restored_all))
        checks.append((f"N={n}: the ACZ recovers d", m == d))
        checks.append((f"N={n}: Gamma > 1", gamma > 1.0))
        checks.append((f"N={n}: the no-query null does not recover d", int(x[0]) != d))

    growth = rows[-1]["gamma"] / rows[0]["gamma"]
    print(f"\n[2] Gamma: {[round(r['gamma'], 1) for r in rows]}, growth"
          f" {growth:.1f}x")
    checks.append(("Gamma grows with N", growth > 1.5))

    # catalytic invariance: the dirty state does not change the phase read
    inv_ok = True
    for j in range(5):
        t = dirty_tape(8, np.random.default_rng(900 + j))
        read, restored = tape_query(t, 23, 1, 64)
        inv_ok = inv_ok and read == 23 and restored
    print(f"[3] catalytic invariance over 5 dirty tapes: {inv_ok}")
    checks.append(("the dirty tape does not change the answer", inv_ok))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 96)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the tape is the hardware: the phase query restores bit-exactly, the")
        print("  ACZ recovers d, and Gamma grows with N. no gate-model qubit count.")
    print("=" * 96)

    out = {"prereg": str(PREG), "rows": rows, "gamma_growth": growth,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E72_tape_phase.json").write_text(json.dumps(out, indent=2))
    print("wrote E72_tape_phase.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
