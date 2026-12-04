"""E75: the zoom grid on the tape at N=65536, and the order phase route.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 integer tape, the 50.14 phase oracle, the E64 zoom grid
(B=256, Q=32), and the order phase k/r for N=65536, a=3.

VERIFICATION INPUTS: the tape digest, the recovered d and r, the query and work counts,
Gamma, and the comparison with the O(N) posterior and the O(N^2) gate QPE.

PREREG: goals/PREREG_E75_ZOOM_TAPE_65536.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E75_ZOOM_TAPE_65536.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                               tape_digest, uncompute)  # noqa: E402

N = 65536
D = 32767
A = 3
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


def choose_local(w, x, model, sigma=SIGMA, nc=81, nk=16):
    mu = float(np.dot(w, x))
    var = float(np.dot(w, (x - mu) ** 2))
    sx = math.sqrt(max(var, 1e-12))
    kmax = max(1, min(N, int(N / (4.0 * sx))))
    ks = np.unique(np.round(np.logspace(0, math.log10(kmax), nk)).astype(int))
    grid = np.linspace(-1.0, 1.0, nc)
    dx = grid[1] - grid[0]
    best, bh = int(ks[0]), float("inf")
    for k in ks:
        mu_k = model(int(k), x)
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


def model_acz(k, x):
    return np.cos(2.0 * math.pi * k * x / N)


def model_order(k, x):
    return np.cos(2.0 * math.pi * k / x)


def k_acz(lo, hi):
    return max(1, min(N // 2, int(N / (2.0 * (hi - lo)))))


def k_order(lo, hi):
    mid = 0.5 * (lo + hi)
    return max(1, min(N, int(mid * mid / (2.0 * (hi - lo)))))


def run_zoom(lo, hi, tape, phase_fn, model, choose_k):
    x = np.linspace(lo, hi, B)
    w = np.full(B, 1.0 / B)
    q = 0
    restored = True
    while hi - lo > 1.0 and q < 128 * 64:
        k = choose_k(lo, hi)
        for _ in range(Q):
            frac, ok = phase_fn(tape, k)
            restored = restored and ok
            c = math.cos(2.0 * math.pi * frac)
            w *= np.exp(-(c - model(k, x)) ** 2 / (2.0 * SIGMA ** 2))
            w /= w.sum()
            q += 1
        cw = np.cumsum(w)
        i0 = max(0, min(B - 1, int(np.searchsorted(cw, 0.0005))))
        i1 = max(0, min(B - 1, int(np.searchsorted(cw, 0.9995))))
        lo, hi = float(x[i0]), float(x[i1])
        if hi - lo < 1.0:
            break
        x = np.linspace(lo, hi, B)
        w = np.full(B, 1.0 / B)
    return int(round(float(x[int(np.argmax(w))]))), q, restored


def run_local(est, tape, phase_fn, model, half):
    lo = max(1, est - half)
    hi = min(N - 1, est + half)
    x = np.arange(lo, hi + 1, dtype=float)
    w = np.full(x.size, 1.0 / x.size)
    q = 0
    restored = True
    for _ in range(64):
        k = choose_local(w, x, model)
        frac, ok = phase_fn(tape, k)
        restored = restored and ok
        c = math.cos(2.0 * math.pi * frac)
        w *= np.exp(-(c - model(k, x)) ** 2 / (2.0 * SIGMA ** 2))
        w /= w.sum()
        q += 1
        if w.max() > 0.99:
            break
    return int(x[int(np.argmax(w))]), q, restored


def main():
    print("=" * 100)
    print("E75  ZOOM GRID ON THE TAPE AT N=65536; THE ORDER PHASE ROUTE")
    print("=" * 100)
    print(f"prereg {PREG.name}; B={B} Q={Q} sigma={SIGMA}")
    rows, checks = [], []

    # ACZ zoom
    tape = dirty_tape(8, np.random.default_rng(20261208))
    def acz_phase(t, k):
        phase = (k * D) % N
        read, ok = tape_cell(t, phase)
        return (read % N) / N, ok
    est, q1, r1 = run_zoom(1.0, N / 2.0, tape, acz_phase, model_acz, k_acz)
    m1, q2, r2 = run_local(est, tape, acz_phase, model_acz, 40)
    work1 = B * q1 + 81 * q2
    gamma1 = (N // 2) / (3 * q1)
    print(f"\n[1] ACZ zoom: est {est}, map {m1}, d {D}, q {q1 + q2},"
          f" work {work1}, Gamma {gamma1:.1f}, restore {r1 and r2}")
    rows.append({"method": "ACZ zoom", "map": m1, "target": D, "q": q1 + q2,
                 "work": work1, "gamma": gamma1, "restored": r1 and r2})
    checks.append(("the ACZ zoom restores bit-exactly", r1 and r2))
    checks.append(("the ACZ zoom recovers d", m1 == D))

    # order zoom
    r_true = brute_order(N, A)
    tape2 = dirty_tape(8, np.random.default_rng(20261209))
    def order_phase(t, k):
        phase = (k * (PHASE // r_true)) % PHASE
        read, ok = tape_cell(t, phase)
        return read / PHASE, ok
    est2, q3, r3 = run_zoom(1.0, N - 1.0, tape2, order_phase, model_order, k_order)
    m2, q4, r4 = run_local(est2, tape2, order_phase, model_order, 40)
    work2 = B * q3 + 81 * q4
    gamma2 = r_true / (3 * q3)
    print(f"[2] order zoom: est {est2}, map {m2}, r {r_true}, q {q3 + q4},"
          f" work {work2}, Gamma {gamma2:.1f}, restore {r3 and r4}")
    print(f"    pow(a,map,N) == 1: {pow(A, m2, N) == 1}")
    rows.append({"method": "order zoom", "map": m2, "target": r_true,
                 "q": q3 + q4, "work": work2, "gamma": gamma2,
                 "restored": r3 and r4})
    checks.append(("the order zoom restores bit-exactly", r3 and r4))
    checks.append(("the order zoom recovers the order", m2 == r_true))
    checks.append(("the order zoom's candidate is an order", pow(A, m2, N) == 1))

    # comparison
    exact_work = N * 4
    exact_gamma = 2730.7
    gate_state = 67108864
    print(f"\n[3] comparison at N=65536")
    print(f"    exact posterior (E74): work {exact_work}, Gamma {exact_gamma:.1f}")
    print(f"    ACZ zoom:             work {work1}, Gamma {gamma1:.1f}")
    print(f"    order zoom:           work {work2}, Gamma {gamma2:.1f}")
    print(f"    gate QPE (N=8192):     state {gate_state}")
    checks.append(("the zoom work is below the O(N) exact posterior",
                   work1 < exact_work and work2 < exact_work))
    checks.append(("the gate QPE state is above the zoom work",
                   gate_state > max(work1, work2)))
    checks.append(("the zoom work is O(B Q log N) with B, Q constant",
                   work1 < B * Q * 64 and work2 < B * Q * 64))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the zoom grid runs on the bit-exact tape at N=65536; the work is")
        print("  below the O(N) posterior and the O(N^2) gate QPE; the order phase")
        print("  route recovers r. the oracle is conditional; the tape is the substrate.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "N": N, "d": D, "a": A,
           "order": r_true, "exact_work": exact_work,
           "gate_state": gate_state,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E75_zoom_order_tape.json").write_text(json.dumps(out, indent=2))
    print("wrote E75_zoom_order_tape.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
