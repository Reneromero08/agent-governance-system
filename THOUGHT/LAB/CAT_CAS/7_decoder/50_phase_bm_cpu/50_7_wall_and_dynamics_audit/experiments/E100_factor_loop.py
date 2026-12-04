"""E100: the self-seeded loop on the factoring constraint p*q=N.

FRAME: readout

OFF-FRAME: this measures the tape-native WalkSAT loop on the multiplier CNF. It is a
wall measurement, not a forward bridge.

For N=pq with m-bit odd factors, the CNF is the bit-vector multiplier p*q=N (Tseitin
gates, ripple-carry adders). The E23 tape holds one cell per CNF variable; the loop is
WalkSAT from the dirty tape assignment, every flip is a tape increment, and `uncompute`
restores the exact digest. pycosat validates that the CNF is satisfiable and the factor
verifies; the tape loop is the self-seeded search.

PREREG: goals/PREREG_E100_FACTOR_LOOP.md
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pycosat

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E100_FACTOR_LOOP.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (dirty_tape, run as tape_run, uncompute,
                                tape_digest)  # noqa: E402

SEED = 10000
MS = [4, 5, 6, 7, 8]
TRIALS = 3
RESTARTS = 2
MAX_FLIPS = 2000


class CNF:
    def __init__(self):
        self.n = 0
        self.clauses = []
    def var(self):
        self.n += 1
        return self.n
    def add(self, lits):
        self.clauses.append(list(lits))
    def AND(self, a, b):
        c = self.var()
        self.add([-a, -b, c]); self.add([a, -c]); self.add([b, -c])
        return c
    def OR(self, a, b):
        c = self.var()
        self.add([a, b, -c]); self.add([-a, c]); self.add([-b, c])
        return c
    def XOR(self, a, b):
        c = self.var()
        self.add([-a, -b, -c]); self.add([a, b, -c])
        self.add([a, -b, c]); self.add([-a, b, c])
        return c


def full_adder(cnf, a, b, cin):
    t = cnf.XOR(a, b)
    s = cnf.XOR(t, cin)
    t1 = cnf.AND(a, b); t2 = cnf.AND(a, cin); t3 = cnf.AND(b, cin)
    cout = cnf.OR(cnf.OR(t1, t2), t3)
    return s, cout


def build_multiplier(N, m):
    cnf = CNF()
    p = [cnf.var() for _ in range(m)]
    q = [cnf.var() for _ in range(m)]
    cnf.add([p[0]]); cnf.add([q[0]])
    acc = [cnf.var() for _ in range(2 * m)]
    for v in acc:
        cnf.add([-v])
    for i in range(m):
        row = [cnf.AND(p[i], q[j]) for j in range(m)]
        carry = None
        for j in range(m):
            pos = i + j
            a = acc[pos]; b = row[j]
            if carry is None:
                s = cnf.XOR(a, b); c = cnf.AND(a, b)
            else:
                s, c = full_adder(cnf, a, b, carry)
            acc[pos] = s; carry = c
        pos = i + m
        while carry is not None:
            if pos >= 2 * m:
                cnf.add([-carry]); break
            s = cnf.XOR(acc[pos], carry); c = cnf.AND(acc[pos], carry)
            acc[pos] = s; carry = c; pos += 1
    for k in range(2 * m):
        cnf.add([acc[k] if (N >> k) & 1 else -acc[k]])
    return cnf, p, q


def lit_true(l, a):
    v = abs(l) - 1
    val = (a >> v) & 1
    return val == 1 if l > 0 else val == 0


def clause_true(c, a):
    return any(lit_true(l, a) for l in c)


def walksat(cnf, a, tape, rng, max_flips):
    prog = []
    for step in range(max_flips):
        unsat = [c for c in cnf.clauses if not clause_true(c, a)]
        if not unsat:
            return step, a, prog
        clause = unsat[rng.randrange(len(unsat))]
        best, best_break = [], 10 ** 9
        for lit in clause:
            v = abs(lit) - 1
            av = a ^ (1 << v)
            br = 0
            for c in cnf.clauses:
                if clause_true(c, a) and not clause_true(c, av):
                    br += 1
            if br < best_break:
                best, best_break = [v], br
            elif br == best_break:
                best.append(v)
        if rng.random() < 0.5:
            v = best[rng.randrange(len(best))]
        else:
            v = abs(clause[rng.randrange(len(clause))]) - 1
        bit = (a >> v) & 1
        delta = 1 if bit == 0 else -1
        tape_run(tape, [(v, delta)])
        prog.append((v, delta))
        a ^= 1 << v
    return None, a, prog


def bits_from(a, var_list):
    x = 0
    for i, v in enumerate(var_list):
        if (a >> (v - 1)) & 1:
            x |= 1 << i
    return x


def main() -> int:
    rng = random.Random(SEED)
    print("=" * 100)
    print("E100  THE SELF-SEEDED LOOP ON THE FACTORING CONSTRAINT")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; trials {TRIALS}; restarts {RESTARTS}; "
          f"max flips {MAX_FLIPS}")
    rows = []
    for m in MS:
        for t in range(TRIALS):
            while True:
                p = int(rng.randrange(1 << (m - 1), 1 << m)) | 1
                q = int(rng.randrange(1 << (m - 1), 1 << m)) | 1
                if p != q:
                    from sympy import isprime
                    if isprime(p) and isprime(q):
                        break
            N = p * q
            cnf, pv, qv = build_multiplier(N, m)
            sol = pycosat.solve(cnf.clauses)
            py_ok = False
            if sol != "UNSAT":
                sset = set(x for x in sol if x > 0)
                pp = bits_from(sum(1 << (v - 1) for v in sset), pv)
                qq = bits_from(sum(1 << (v - 1) for v in sset), qv)
                py_ok = pp * qq == N or qq * pp == N
            successes = 0
            best_flips = None
            restores = 0
            t0 = time.time()
            for r in range(RESTARTS):
                tape = dirty_tape(cnf.n, np.random.default_rng(SEED + 100 * m + 10 * t + r))
                before = tape_digest(tape)
                a = sum(((int(tape[i]) & 1) << i) for i in range(cnf.n))
                steps, a2, prog = walksat(cnf, a, tape, rng, MAX_FLIPS)
                if steps is not None:
                    pp = bits_from(a2, pv)
                    qq = bits_from(a2, qv)
                    if pp * qq == N or qq * pp == N:
                        successes += 1
                        best_flips = steps if best_flips is None else min(best_flips, steps)
                uncompute(tape, prog)
                if tape_digest(tape) == before:
                    restores += 1
            dt = time.time() - t0
            rows.append({"m": m, "N": N, "p": p, "q": q,
                         "vars": cnf.n, "clauses": len(cnf.clauses),
                         "pycosat_ok": py_ok, "successes": successes,
                         "restores": restores, "best_flips": best_flips,
                         "time_s": dt})
            print(f"m={m} N={N} p={p} q={q} vars={cnf.n} clauses={len(cnf.clauses)} "
                  f"pycosat={py_ok} success={successes}/{RESTARTS} "
                  f"restore={restores}/{RESTARTS} best_flips={best_flips} time={dt:.2f}s")

    by_m = {}
    for r in rows:
        by_m.setdefault(r["m"], []).append(r)
    succ_rate = {m: sum(x["successes"] for x in rs) / (len(rs) * RESTARTS)
                 for m, rs in by_m.items()}
    flips = {m: [x["best_flips"] for x in rs if x["best_flips"]]
             for m, rs in by_m.items()}
    checks = []
    checks.append(("C1 pycosat validates the multiplier CNF for every instance",
                   all(r["pycosat_ok"] for r in rows)))
    checks.append(("C2 every tape restores bit-exactly",
                   all(r["restores"] == RESTARTS for r in rows)))
    checks.append(("C3 the success rate is non-increasing in m",
                   all(succ_rate[MS[i]] >= succ_rate[MS[i + 1]]
                       for i in range(len(MS) - 1))))
    checks.append(("C4 m=4 is solvable and m=8 is at or beyond the wall",
                   succ_rate[4] > 0 and succ_rate[8] < 1))
    checks.append(("C5 the flips to success grow with m (where present)",
                   all((not flips[MS[i]]) or (not flips[MS[i + 1]])
                       or min(flips[MS[i + 1]]) >= min(flips[MS[i]])
                       for i in range(len(MS) - 1))))
    checks.append(("C6 the search is a search: successes < restarts at some m",
                   any(v < 1 for v in succ_rate.values())))

    failed = [name for name, ok in checks if not ok]
    print()
    print(f"success rates: {succ_rate}")
    print(f"best flips:    {flips}")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "success_rates": {str(k): v for k, v in succ_rate.items()},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E100_factor_loop.json").write_text(json.dumps(out, indent=2))
    print("wrote E100_factor_loop.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
