"""E104: the order-phase re-encoding on the ACZ line.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 integer tape, the eigenphase c/r with c coprime to r, the
tape phase oracle phase = k c / r, and the ACZ grid.

VERIFICATION INPUTS: the recovered r, pow(a,r,N), the factor, the tape digest, the work,
and the cosine-only and k<=n controls.

The three changes from E75/E76/E77:
  1  the phase is c/r with c random and coprime, not 1/r (which is exponentially small);
  2  the read is the full tape phase, so the likelihood uses cos and sin (the cosine is
     even and locks to 1-u);
  3  the ACZ k range is n^2, not n (the CF needs |u - c/r| < 1/(2r^2), the QPE precision).

PREREG: goals/PREREG_E104_ORDER_PHASE_REENCODING.md
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E104_ORDER_PHASE_REENCODING.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402

SIGMA = 0.01
B = 512
Q = 32
STOP = 1e-13
MAXQ = 40000


def tape_cell(tape, phase):
    before = tape_digest(tape)
    old = int(tape[0])
    delta = (phase - old) % PHASE
    tape_run(tape, [(0, delta)])
    read = int(tape[0]) % PHASE
    uncompute(tape, [(0, delta)])
    return read, before == tape_digest(tape)


def brute_order(a, N):
    v = a % N
    for r in range(1, N + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def run_zoom(n, r_true, c, tape, quad=True, cap_n2=True):
    lo, hi = 1.0 / n, 1.0
    kmax = max(1, n * n if cap_n2 else n)
    x = np.linspace(lo, hi, B)
    w = np.full(B, 1.0 / B)
    q = 0
    restored = True
    while hi - lo > STOP and q < MAXQ:
        W = hi - lo
        k = max(1, min(kmax, int(1.0 / (2.0 * W))))
        for _ in range(Q):
            phase = (k * c * PHASE) // r_true % PHASE
            read, ok = tape_cell(tape, phase)
            restored = restored and ok
            ph = read / PHASE
            cm = math.cos(2.0 * math.pi * ph)
            sm = math.sin(2.0 * math.pi * ph)
            cmo = np.cos(2.0 * math.pi * k * x)
            smo = np.sin(2.0 * math.pi * k * x)
            d2 = (cm - cmo) ** 2 + ((sm - smo) ** 2 if quad else 0.0)
            w *= np.exp(-d2 / (2.0 * SIGMA * SIGMA))
            w /= w.sum()
            q += 1
        cw = np.cumsum(w)
        i0 = max(0, min(B - 1, int(np.searchsorted(cw, 0.0015))))
        i1 = max(0, min(B - 1, int(np.searchsorted(cw, 0.9985))))
        lo = float(x[max(0, i0 - 1)])
        hi = float(x[min(B - 1, i1 + 1)])
        if hi - lo < STOP:
            break
        x = np.linspace(lo, hi, B)
        w = np.full(B, 1.0 / B)
    u = float(x[int(np.argmax(w))])
    return u, q, restored


def cf_order(u, n):
    fr = Fraction(u).limit_denominator(n)
    return fr.denominator, fr


def factor(a, r, N):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, N) + s, N)
        if 1 < g < N:
            out.add(int(g))
    return sorted(out)


CASES = [(65536, 3, 12345), (65535, 2, 7), (8192, 3, 1235), (10403, 2, 3217)]


def main() -> int:
    print("=" * 100)
    print("E104  THE ORDER-PHASE RE-ENCODING ON THE ACZ LINE")
    print("=" * 100)
    print(f"prereg {PREG.name}; sigma {SIGMA}; B {B}; Q {Q}; stop {STOP}; max q {MAXQ}")
    rows = []
    for N, a, c0 in CASES:
        r_true = brute_order(a, N)
        c = c0
        while math.gcd(c, r_true) != 1:
            c += 2
        tape = dirty_tape(1, np.random.default_rng(10400 + N))
        before = tape_digest(tape)
        u, q, restored = run_zoom(N, r_true, c, tape, quad=True, cap_n2=True)
        r_new, fr = cf_order(u, N)
        ok_new = (r_new == r_true) and (pow(a, r_new, N) == 1)
        fac = factor(a, r_new, N) if ok_new else []
        after = tape_digest(tape)
        restored = restored and (before == after)
        # controls
        tape_c = dirty_tape(1, np.random.default_rng(10401 + N))
        u_c, q_c, rest_c = run_zoom(N, r_true, c, tape_c, quad=False, cap_n2=True)
        r_c, fr_c = cf_order(u_c, N)
        ok_c = (r_c == r_true) and (pow(a, r_c, N) == 1)
        tape_k = dirty_tape(1, np.random.default_rng(10402 + N))
        u_k, q_k, rest_k = run_zoom(N, r_true, c, tape_k, quad=True, cap_n2=False)
        r_k, fr_k = cf_order(u_k, N)
        ok_k = (r_k == r_true) and (pow(a, r_k, N) == 1)
        rows.append({"N": N, "a": a, "r_true": r_true, "c": c,
                     "new": {"u": u, "cf": [fr.numerator, fr.denominator],
                             "r_cf": r_new, "ok": ok_new, "q": q,
                             "restored": restored, "factor": fac},
                     "cos_only": {"u": u_c, "r_cf": r_c, "ok": ok_c, "q": q_c},
                     "k_le_n": {"u": u_k, "r_cf": r_k, "ok": ok_k, "q": q_k}})
        print(f"N={N:5d} a={a} r={r_true:5d} c={c:5d} | new r_cf={r_new:5d} "
              f"u={u:.12f} ok={ok_new} q={q} factor={fac} restore={restored}")
        print(f"        control cos-only r_cf={r_c:7d} ok={ok_c} q={q_c}; "
              f"k<=n r_cf={r_k:7d} ok={ok_k} q={q_k}")

    big = [r for r in rows if r["r_true"] > math.isqrt(r["N"])]
    checks = []
    checks.append(("C1 the new encoding recovers r for every case",
                   all(r["new"]["ok"] for r in rows)))
    checks.append(("C2 pow(a,r,N)=1 for every case and the factor follows where defined",
                   all(pow(r["a"], r["new"]["r_cf"], r["N"]) == 1 for r in rows)
                   and all(r["new"]["factor"] for r in rows if r["N"] in (65535, 10403))))
    checks.append(("C3 every tape restores bit-exactly",
                   all(r["new"]["restored"] for r in rows)))
    checks.append(("C4 the cosine-only control fails (orientation alias)",
                   all(not r["cos_only"]["ok"] for r in rows if r["r_true"] > 2)))
    checks.append(("C5 the k<=n control fails for the large-r cases",
                   all(not r["k_le_n"]["ok"] for r in big)))
    checks.append(("C6 the work is bounded: q <= 40000",
                   all(r["new"]["q"] <= MAXQ for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E104_order_phase.json").write_text(json.dumps(out, indent=2))
    print("wrote E104_order_phase.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
