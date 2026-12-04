"""E74: the tape at N=1024-8192. Gate-level QPE and adaptive ACZ.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 integer tape, the 50.14 phase oracle, the adaptive cosine
zoom, the E39 QPE gates, and N in {1024,2048,4096,8192}.

VERIFICATION INPUTS: the tape digest, the ACZ recovery, the QPE order and inverse error,
the state size, Gamma, and the work scaling.

PREREG: goals/PREREG_E74_TAPE_1024_2048.md, declared before this run.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E74_TAPE_1024_2048.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                               tape_digest, uncompute)  # noqa: E402
from E71_exact_inverse import qpe_state, qpe_inverse  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

ACZ_CASES = ((1024, 511), (4096, 2047), (16384, 8191), (65536, 32767))
QPE_CASES = ((1024, 3, 10, 10), (2048, 3, 11, 11), (4096, 3, 12, 12), (8192, 3, 13, 13))
SIGMA = 0.01


def tape_query(tape, d, k, n):
    before = tape_digest(tape)
    old = int(tape[0])
    phase = (k * d) % n
    delta = (phase - old) % PHASE
    tape_run(tape, [(0, delta)])
    read = int(tape[0]) % n
    uncompute(tape, [(0, delta)])
    return read, before == tape_digest(tape)


def choose_k(w, x, n, sigma=SIGMA, nc=81, nk=16):
    mu = float(np.dot(w, x))
    var = float(np.dot(w, (x - mu) ** 2))
    sx = math.sqrt(max(var, 1e-12))
    kmax = max(1, min(n // 2, int(n / (4.0 * sx))))
    ks = np.unique(np.round(np.logspace(0, math.log10(kmax), nk)).astype(int))
    ks = ks[(ks >= 1) & (ks <= n // 2)]
    grid = np.linspace(-1.0, 1.0, nc)
    dx = grid[1] - grid[0]
    best, bh = int(ks[0]), float("inf")
    for k in ks:
        mu_k = np.cos(2.0 * np.pi * int(k) * x / n)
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


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def digest(state):
    return hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()


def main():
    print("=" * 100)
    print("E74  THE TAPE AT N=1024-8192: GATE QPE AND ACZ")
    print("=" * 100)
    print(f"prereg {PREG.name}; E23 tape; more bits, more Gamma")
    rows, checks = [], []

    print("\n[1] the ACZ on the integer tape")
    print(f"{'N':>6} {'d':>6} {'q':>3} {'read':>5} {'restore':>8} {'map':>6}"
          f" {'ok':>4} {'Gamma':>8}")
    for n, d in ACZ_CASES:
        rng = np.random.default_rng(20261207 + n)
        tape = dirty_tape(8, rng)
        x = np.arange(1, n // 2, dtype=float)
        w = np.full(x.size, 1.0 / x.size)
        q = 0
        reads = True
        restored = True
        for _ in range(64):
            k = choose_k(w, x, n)
            phase, ok = tape_query(tape, d, k, n)
            reads = reads and (phase == (k * d) % n)
            restored = restored and ok
            c = math.cos(2.0 * math.pi * phase / n)
            w *= np.exp(-(c - np.cos(2.0 * math.pi * k * x / n)) ** 2 / (2.0 * SIGMA ** 2))
            w /= w.sum()
            q += 1
            if w.max() > 0.999:
                break
        m = int(x[int(np.argmax(w))])
        gamma = (n // 2) / (3 * q)
        print(f"{n:>6} {d:>6} {q:>3} {str(reads):>5} {str(restored):>8}"
              f" {m:>6} {str(m == d):>4} {gamma:>8.1f}")
        rows.append({"method": "ACZ", "N": n, "d": d, "q": q, "reads": reads,
                     "restored": restored, "map": m, "ok": m == d,
                     "gamma": gamma, "state": 8})
        checks.append((f"ACZ N={n}: the tape read is k*d mod N", reads))
        checks.append((f"ACZ N={n}: the tape restores bit-exactly", restored))
        checks.append((f"ACZ N={n}: the ACZ recovers d", m == d))
        checks.append((f"ACZ N={n}: Gamma > 10", gamma > 10.0))

    print("\n[2] the gate-level QPE on the state vector")
    print(f"{'N':>6} {'a':>2} {'T':>2} {'w':>2} {'order':>6} {'map':>5}"
          f" {'inv_err':>10} {'state':>8} {'Gamma':>7}")
    for n, a, t, w in QPE_CASES:
        dim_c, dim_w = 1 << t, 1 << w
        init = np.zeros((dim_c, dim_w), dtype=complex)
        init[0, 1 % dim_w] = 1.0
        psi = qpe_state(n, a, t, w)
        prob = (np.abs(psi) ** 2).sum(axis=1)
        x = int(np.argmax(prob))
        true = brute_order(n, a)
        r = recover_order(n, a, x, t)
        out = qpe_inverse(psi, n, a, t, w)
        err = float(np.linalg.norm(out - init))
        gamma = (n // 2) / (t * t + t)
        print(f"{n:>6} {a:>2} {t:>2} {w:>2} {true:>6} {r:>5}"
              f" {err:>10.2e} {dim_c * dim_w:>8} {gamma:>7.1f}")
        rows.append({"method": "QPE", "N": n, "a": a, "T": t, "w": w,
                     "order": true, "map": r, "ok": r == true,
                     "inv_err": err, "state": dim_c * dim_w, "gamma": gamma})
        checks.append((f"QPE N={n}: the gates recover the order", r == true))
        checks.append((f"QPE N={n}: the inverse restores to < 1e-12", err < 1e-12))
        checks.append((f"QPE N={n}: Gamma > 1", gamma > 1.0))

    acz = [r for r in rows if r["method"] == "ACZ"]
    qpe = [r for r in rows if r["method"] == "QPE"]
    a_growth = acz[-1]["gamma"] / acz[0]["gamma"]
    q_growth = qpe[-1]["gamma"] / qpe[0]["gamma"]
    print(f"\n[3] Gamma growth: ACZ {a_growth:.1f}x, QPE {q_growth:.1f}x")
    print(f"    ACZ state: 8 tape cells + the O(N) posterior")
    print(f"    QPE state: 2^(T+w) = {qpe[-1]['state']} amplitudes at N={qpe[-1]['N']}")
    checks.append(("the ACZ Gamma grows with N", a_growth > 2.0))
    checks.append(("the QPE Gamma grows with N", q_growth > 1.5))
    checks.append(("the ACZ tape is bit-exact at every N",
                   all(r["restored"] and r["reads"] for r in acz)))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the tape is the substrate: the ACZ is bit-exact and its Gamma grows to")
        print("  N=8192; the gate QPE recovers the order at N=4096. the ACZ's posterior")
        print("  is O(N) and the QPE's state is O(N^2), so neither total is poly(log N);")
        print("  the O(r) grating is avoided, the scan is not.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "acz_growth": a_growth,
           "qpe_growth": q_growth,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E74_tape_1024_2048.json").write_text(json.dumps(out, indent=2))
    print("wrote E74_tape_1024_2048.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
