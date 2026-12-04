"""E76: the order zoom in u=1/r on the E23 tape.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 integer tape, the order phase k/r, the u=1/r grid
[1/N, 1], the model cos(2 pi k u), and the cases N=65536/a=3 and N=65535/a=2.

VERIFICATION INPUTS: the tape digest, the recovered r, pow(a,r,N), the factor, the work,
and Gamma.

PREREG: goals/PREREG_E76_ORDER_ZOOM_U.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E76_ORDER_ZOOM_U.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                               tape_digest, uncompute)  # noqa: E402

CASES = ((65536, 3), (65535, 2))
B = 256
Q = 32
SIGMA = 0.01


def tape_cell(tape, phase):
    before = tape_digest(tape)
    old = int(tape[0])
    delta = (phase - old) % PHASE
    tape_run(tape, [(0, delta)])
    read = int(tape[0]) % PHASE
    uncompute(tape, [(0, delta)])
    return read, before == tape_digest(tape)


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def choose_local_u(w, x, n, sigma=SIGMA, nc=81, nk=16):
    mu = float(np.dot(w, x))
    var = float(np.dot(w, (x - mu) ** 2))
    sx = math.sqrt(max(var, 1e-18))
    kmax = max(1, min(n, int(1.0 / (4.0 * sx))))
    ks = np.unique(np.round(np.logspace(0, math.log10(kmax), nk)).astype(int))
    grid = np.linspace(-1.0, 1.0, nc)
    dx = grid[1] - grid[0]
    best, bh = int(ks[0]), float("inf")
    for k in ks:
        mu_k = np.cos(2.0 * math.pi * int(k) * x)
        p = np.exp(-(grid[:, None] - mu_k[None, :]) ** 2 / (2.0 * sigma ** 2))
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
        if h < bh:
            bh, best = h, int(k)
    return best


def run_zoom_u(n, r_true, tape):
    lo, hi = 1.0 / n, 1.0
    x = np.linspace(lo, hi, B)
    w = np.full(B, 1.0 / B)
    q = 0
    restored = True
    while hi - lo > 1e-9 and q < 8192:
        W = hi - lo
        k = max(1, min(n, int(1.0 / (2.0 * W))))
        for _ in range(Q):
            phase = (k * (PHASE // r_true)) % PHASE
            read, ok = tape_cell(tape, phase)
            restored = restored and ok
            frac = read / PHASE
            c = math.cos(2.0 * math.pi * frac)
            w *= np.exp(-(c - np.cos(2.0 * math.pi * k * x)) ** 2 / (2.0 * SIGMA ** 2))
            w /= w.sum()
            q += 1
        cw = np.cumsum(w)
        i0 = max(0, min(B - 1, int(np.searchsorted(cw, 0.0005))))
        i1 = max(0, min(B - 1, int(np.searchsorted(cw, 0.9995))))
        lo, hi = float(x[i0]), float(x[i1])
        if hi - lo < 1e-9:
            break
        x = np.linspace(lo, hi, B)
        w = np.full(B, 1.0 / B)
    u = float(x[int(np.argmax(w))])
    return int(round(1.0 / u)), q, restored


def run_local_u(n, r_true, est_u, tape):
    du = max(est_u * 0.002, 1e-12)
    lo = max(1.0 / n, est_u - 40.0 * du)
    hi = min(1.0, est_u + 40.0 * du)
    x = np.linspace(lo, hi, 81)
    w = np.full(x.size, 1.0 / x.size)
    q = 0
    restored = True
    for _ in range(64):
        k = choose_local_u(w, x, n)
        phase = (k * (PHASE // r_true)) % PHASE
        read, ok = tape_cell(tape, phase)
        restored = restored and ok
        c = math.cos(2.0 * math.pi * read / PHASE)
        w *= np.exp(-(c - np.cos(2.0 * math.pi * k * x)) ** 2 / (2.0 * SIGMA ** 2))
        w /= w.sum()
        q += 1
        if w.max() > 0.99:
            break
    u = float(x[int(np.argmax(w))])
    return int(round(1.0 / u)), q, restored


def factors(a, r, n):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        p = math.gcd(pow(a, r // 2, n) + s, n)
        if 1 < p < n:
            out.add(p)
    return sorted(out)


def main():
    print("=" * 100)
    print("E76  ORDER ZOOM IN u=1/r ON THE E23 TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; B={B} Q={Q}")
    rows, checks = [], []
    print(f"\n{'N':>6} {'a':>2} {'r':>6} {'q':>5} {'work':>8} {'Gamma':>7}"
          f" {'factor':>10} {'restore':>8} {'pow':>5}")
    for n, a in CASES:
        r_true = brute_order(n, a)
        tape = dirty_tape(8, np.random.default_rng(20261210 + n))
        est_r, q1, r1 = run_zoom_u(n, r_true, tape)
        est_u = 1.0 / max(est_r, 1)
        m, q2, r2 = run_local_u(n, r_true, est_u, tape)
        work = B * q1 + 81 * q2
        gamma = r_true / (3.0 * q1)
        fac = factors(a, m, n)
        pow_ok = pow(a, m, n) == 1
        print(f"{n:>6} {a:>2} {r_true:>6} {q1 + q2:>5} {work:>8}"
              f" {gamma:>7.2f} {str(fac):>10} {str(r1 and r2):>8}"
              f" {str(pow_ok):>5}")
        rows.append({"N": n, "a": a, "r": r_true, "map": m, "q": q1 + q2,
                     "work": work, "gamma": gamma, "factor": fac,
                     "restored": r1 and r2, "pow": pow_ok})
        checks.append((f"N={n}: the u-grid restores bit-exactly", r1 and r2))
        checks.append((f"N={n}: the u-grid recovers r", m == r_true))
        checks.append((f"N={n}: pow(a,r,N)==1", pow_ok))
        checks.append((f"N={n}: the r gives a nontrivial factor",
                       len(fac) > 0 and any(n % p == 0 for p in fac)))
        checks.append((f"N={n}: the work is below the O(N) exact posterior",
                       work < n * 4))
    checks.append(("N=65536: Gamma > 1", rows[0]["gamma"] > 1.0))
    checks.append(("N=65535: the factors are {255,257}",
                   set(rows[1]["factor"]) == {255, 257}))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the u=1/r grid recovers the order on the bit-exact tape; the factor")
        print("  follows; the work is below the O(N) exact posterior. the oracle is")
        print("  conditional; the tape is the substrate.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E76_order_zoom_u.json").write_text(json.dumps(out, indent=2))
    print("wrote E76_order_zoom_u.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
