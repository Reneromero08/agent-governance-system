"""E77: the alias-aware u=1/r order grid on the E23 tape.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 integer tape, the order phase k/r, the u grid [1/N,1/3),
the low-branch 99.7% interval, the entropy-greedy k, and the pow verifier.

VERIFICATION INPUTS: the tape digest, the recovered r, pow(a,r,N), the factor, the work,
and Gamma.

PREREG: goals/PREREG_E77_ALIAS_AWARE_U.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E77_ALIAS_AWARE_U.md"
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


def choose_k_u(w, x, n, sigma=SIGMA, nk=16, nc=81):
    ks = np.unique(np.round(np.logspace(0, math.log10(n), nk)).astype(int))
    grid = np.linspace(-1.0, 1.0, nc)
    dx = grid[1] - grid[0]
    best, bh = 1, float("inf")
    for k in ks:
        mu = np.cos(2.0 * math.pi * int(k) * x)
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
        if h < bh:
            bh, best = h, int(k)
    return best


def components(w, x):
    mx = w.max()
    mask = w > 0.01 * mx
    idx = np.flatnonzero(mask)
    comps = []
    if len(idx) == 0:
        return comps
    start = int(idx[0])
    end = start
    for i in idx[1:]:
        i = int(i)
        if i == end + 1:
            end = i
        else:
            comps.append((start, end))
            start = i
            end = i
    comps.append((start, end))
    return comps


def run_zoom(n, r_true, tape):
    lo, hi = 1.0 / n, 1.0 / 3.0
    x = np.linspace(lo, hi, B)
    w = np.full(B, 1.0 / B)
    q = 0
    restored = True
    comps = []
    while hi - lo > 1e-9 and q < 8192:
        k = choose_k_u(w, x, n)
        for _ in range(Q):
            phase = (k * (PHASE // r_true)) % PHASE
            read, ok = tape_cell(tape, phase)
            restored = restored and ok
            c = math.cos(2.0 * math.pi * read / PHASE)
            w *= np.exp(-(c - np.cos(2.0 * math.pi * k * x)) ** 2 / (2.0 * SIGMA ** 2))
            w /= w.sum()
            q += 1
        comps = components(w, x)
        if not comps:
            break
        start, end = comps[0]
        seg = w[start:end + 1]
        cw = np.cumsum(seg) / seg.sum()
        i0 = start + int(np.searchsorted(cw, 0.0015))
        i1 = start + int(np.searchsorted(cw, 0.9985))
        lo, hi = float(x[i0]), float(x[i1])
        if hi - lo < 1e-9:
            break
        x = np.linspace(lo, hi, B)
        w = np.full(B, 1.0 / B)
    u = float(x[int(np.argmax(w))])
    return int(round(1.0 / u)), q, comps, x, restored


def run_local(n, r_true, est_u, tape):
    du = max(est_u * 0.002, 1e-12)
    lo = max(1.0 / n, est_u - 40.0 * du)
    hi = min(1.0 / 3.0, est_u + 40.0 * du)
    x = np.linspace(lo, hi, 81)
    w = np.full(x.size, 1.0 / x.size)
    q = 0
    restored = True
    for _ in range(64):
        k = choose_k_u(w, x, n)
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
    print("E77  ALIAS-AWARE u=1/r ORDER GRID ON THE E23 TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; B={B} Q={Q}; range [1/N,1/3); low branch; pow verifier")
    rows, checks = [], []
    print(f"\n{'N':>6} {'a':>2} {'r':>6} {'q':>5} {'work':>8} {'Gamma':>7}"
          f" {'factor':>10} {'restore':>8} {'pow':>5}")
    for n, a in CASES:
        r_true = brute_order(n, a)
        tape = dirty_tape(8, np.random.default_rng(20261211 + n))
        est_r, q1, comps, xz, r1 = run_zoom(n, r_true, tape)
        est_u = 1.0 / max(est_r, 1)
        m, q2, r2 = run_local(n, r_true, est_u, tape)
        if pow(a, m, n) != 1:
            for s, e in comps:
                uu = 0.5 * (float(xz[s]) + float(xz[e]))
                cand = int(round(1.0 / uu))
                if pow(a, cand, n) == 1:
                    m = cand
                    break
        pow_ok = pow(a, m, n) == 1
        fac = factors(a, m, n)
        work = B * q1 + 81 * q2
        gamma = r_true / (3.0 * q1)
        print(f"{n:>6} {a:>2} {r_true:>6} {q1 + q2:>5} {work:>8}"
              f" {gamma:>7.2f} {str(fac):>10} {str(r1 and r2):>8}"
              f" {str(pow_ok):>5}")
        rows.append({"N": n, "a": a, "r": r_true, "map": m, "q": q1 + q2,
                     "work": work, "gamma": gamma, "factor": fac,
                     "restored": r1 and r2, "pow": pow_ok,
                     "components": len(comps)})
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
        print("  the alias-aware u grid recovers the order on the bit-exact tape; the")
        print("  pow verifier and the factor follow; the work is below the O(N) posterior.")
        print("  the oracle is conditional; the tape is the substrate.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E77_alias_u_order.json").write_text(json.dumps(out, indent=2))
    print("wrote E77_alias_u_order.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
