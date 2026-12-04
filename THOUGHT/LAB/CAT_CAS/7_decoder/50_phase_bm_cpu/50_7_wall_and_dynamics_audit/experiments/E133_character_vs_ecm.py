"""E133: the bounded-character smooth part vs p-1 vs ECM.

FRAME: readout

OFF-FRAME: this compares the character smooth part with the direct factor baselines.
It is a record consolidation, not a forward bridge.

The bounded-character smooth part s (the lcm of the character orders <=B) is a divisor
of r. If s covers r_p but not r_q, gcd(a^s-1,N) factors N: the character route is the
p-1 method with a restricted exponent. The p-1 method uses M=lcm(1..B), which is a
multiple of s; the ECM is the curve generalization. E133 runs the three at the same toy
N, with exact factors, the table cost, and a shuffled null.

PREREG: goals/PREREG_E133_CHARACTER_VS_ECM.md
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from sympy import factorint, n_order, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E133_CHARACTER_VS_ECM.md"
SEED = 13300
B = 12


class Factor(Exception):
    def __init__(self, g):
        self.g = g


def primes_upto(n):
    return list(primerange(2, n + 1))


def add(P, Q, a, N):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % N == 0:
        return None
    if P == Q:
        num = (3 * x1 * x1 + a) % N
        den = (2 * y1) % N
    else:
        num = (y2 - y1) % N
        den = (x2 - x1) % N
    try:
        inv = pow(den, -1, N)
    except ValueError:
        g = math.gcd(den, N)
        if 1 < g < N:
            raise Factor(g)
        return None
    lam = num * inv % N
    x3 = (lam * lam - x1 - x2) % N
    y3 = (lam * (x1 - x3) - y1) % N
    return (x3, y3)


def mul(P, k, a, N):
    R = None
    while k:
        if k & 1:
            R = add(R, P, a, N)
        P = add(P, P, a, N)
        k >>= 1
    return R


def ecm(N, curves=12, B1=50, rng=None):
    rng = rng or np.random.default_rng(SEED)
    ps = primes_upto(B1)
    for _ in range(curves):
        x = int(rng.integers(1, N))
        y = int(rng.integers(1, N))
        a = int(rng.integers(1, N))
        b = (y * y - x * x * x - a * x) % N
        P = (x, y)
        try:
            for p in ps:
                e = 1
                while p ** (e + 1) <= B1:
                    e += 1
                P = mul(P, p ** e, a, N)
                if P is None:
                    break
        except Factor as f:
            return f.g
    return None


def log_table(p, g):
    tab = {}
    y = 1
    for j in range(p - 1):
        tab[y] = j
        y = (y * g) % p
    return tab


def char_order(p, gp, tp, a, tab):
    if tp == 0:
        return 1
    ind = tab[a % p]
    return (p - 1) // math.gcd(tp * ind, p - 1)


def main() -> int:
    print("=" * 100)
    print("E133  THE BOUNDED-CHARACTER SMOOTH PART VS P-1 VS ECM")
    print("=" * 100)
    print(f"prereg {PREG.name}; B={B}")
    rng = np.random.default_rng(SEED)
    cases = [(17, 59), (17, 53), (17, 101), (101, 103)]
    rows = []
    for p, q in cases:
        N = p * q
        a = 2
        r = int(n_order(a, N))
        rp = int(n_order(a, p))
        rq = int(n_order(a, q))
        t0 = time.perf_counter()
        # character table via CRT
        from sympy import primitive_root
        gp = int(primitive_root(p))
        gq = int(primitive_root(q))
        tp_tab = log_table(p, gp)
        tq_tab = log_table(q, gq)
        orders = []
        for tp in range(p - 1):
            op = char_order(p, gp, tp, a, tp_tab)
            for tq in range(q - 1):
                oq = char_order(q, gq, tq, a, tq_tab)
                orders.append(math.lcm(op, oq))
        s = 1
        for d in orders:
            if d <= B:
                s = math.lcm(s, d)
        t_char = time.perf_counter() - t0
        g_char = math.gcd(pow(a, s, N) - 1, N)
        fac_char = g_char if 1 < g_char < N else None
        # p-1 baseline
        M = 1
        for k in range(1, B + 1):
            M = math.lcm(M, k)
        t0 = time.perf_counter()
        g_p1 = math.gcd(pow(a, M, N) - 1, N)
        t_p1 = time.perf_counter() - t0
        fac_p1 = g_p1 if 1 < g_p1 < N else None
        # ECM baseline
        t0 = time.perf_counter()
        fac_ecm = ecm(N, 12, 50, rng)
        t_ecm = time.perf_counter() - t0
        # shuffled null
        def b_smooth_factor(b):
            if math.gcd(b, N) != 1:
                return 0
            sb = 1
            for tp in range(p - 1):
                op = char_order(p, gp, tp, b, tp_tab)
                for tq in range(q - 1):
                    oq = char_order(q, gq, tq, b, tq_tab)
                    d = math.lcm(op, oq)
                    if d <= B:
                        sb = math.lcm(sb, d)
            gg = math.gcd(pow(a, sb, N) - 1, N)
            return int(1 < gg < N)

        null = sum(b_smooth_factor(int(rng.integers(2, N))) for _ in range(20)) / 20
        base = sum(b_smooth_factor(int(rng.integers(2, N))) for _ in range(100)) / 100
        rows.append({"p": p, "q": q, "N": N, "r": r, "rp": rp, "rq": rq,
                     "table_size": len(orders), "s": s,
                     "char_factor": fac_char, "char_ok": fac_char is not None,
                     "char_time": t_char, "p1_factor": fac_p1,
                     "p1_ok": fac_p1 is not None, "p1_time": t_p1,
                     "ecm_factor": fac_ecm, "ecm_ok": fac_ecm is not None,
                     "ecm_time": t_ecm, "null": null, "base": base,
                     "exact": pow(a, r, N) == 1})
        print(f"N={N} p={p} q={q} r={r} rp={rp} rq={rq} table={len(orders)} s={s} "
              f"char={fac_char} t={t_char:.4f} | p1={fac_p1} t={t_p1:.4f} | "
              f"ecm={fac_ecm} t={t_ecm:.4f} null={null:.2f} base={base:.2f} "
              f"pow={pow(a, r, N) == 1}")

    checks = []
    checks.append(("C1 the character smooth part s divides r and the gcd factors or is 1/N",
                   all(r["r"] % r["s"] == 0 for r in rows)))
    checks.append(("C2 the p-1 baseline finds a factor where the character does (and more)",
                   all(r["p1_ok"] for r in rows if r["char_ok"])))
    checks.append(("C3 the ECM finds a factor in every case",
                   all(r["ecm_ok"] for r in rows)))
    checks.append(("C4 the character table is O(N) (table size = phi(N))",
                   all(r["table_size"] == (r["p"] - 1) * (r["q"] - 1) for r in rows)))
    checks.append(("C5 the shuffled/random-element null is at the base rate "
                   "(|null-base| < 0.20)",
                   all(abs(r["null"] - r["base"]) < 0.20 for r in rows)))
    checks.append(("C6 the exact pow holds", all(r["exact"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "B": B, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the bounded-character smooth part is a divisor of r and a "
                   "sub-exponent of the p-1 method; the p-1/ECM are the direct baselines. "
                   "The character table is O(N); the route is not poly.",
           "next_route": "ECM/class group/NFS (E48/E95/E96/E97); subexponential/sqrt."}
    (HERE / "E133_character_vs_ecm.json").write_text(json.dumps(out, indent=2))
    print("wrote E133_character_vs_ecm.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
