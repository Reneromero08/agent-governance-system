"""E101: the strengthened factoring search at m=4.

FRAME: readout

OFF-FRAME: this separates heuristic failure from constraint hardness on the factoring
CNF. It is a wall measurement, not a forward bridge.

The CNF is the bit-vector multiplier p*q=N. pycosat (CDCL) validates it. The local
search is a C WalkSAT with 50 restarts, 20000 flips, and 50% noise. A successful flip
sequence is replayed on the E23 tape: the initial assignment is the dirty tape, every
flip is a tape increment, the factor is extracted, and `uncompute` restores.

PREREG: goals/PREREG_E101_STRONG_FACTOR.md
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pycosat
from sympy import isprime, nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E101_STRONG_FACTOR.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (dirty_tape, run as tape_run, uncompute,
                                tape_digest)  # noqa: E402

SEED = 10100
MS = [4, 5, 6, 7, 8]
RESTARTS = 50
MAX_FLIPS = 20000
NOISE = 50
BIN = HERE / "e101_walksat"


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


def bits_from(a, var_list):
    x = 0
    for i, v in enumerate(var_list):
        if (a >> (v - 1)) & 1:
            x |= 1 << i
    return x


def write_cnf(cnf, path):
    with open(path, "w") as f:
        f.write(f"{cnf.n} {len(cnf.clauses)}\n")
        for c in cnf.clauses:
            f.write(str(len(c)) + " " + " ".join(map(str, c)) + "\n")


def replay(cnf, pv, qv, N, bits, flips):
    nvars = cnf.n
    tape = dirty_tape(nvars, np.random.default_rng(SEED + N))
    for v in range(nvars):
        tape[v] = (int(tape[v]) & ~1) | int(bits[v])
    before = tape_digest(tape)
    prog = []
    for v in flips:
        bit = int(tape[v]) & 1
        delta = 1 if bit == 0 else -1
        tape_run(tape, [(v, delta)])
        prog.append((v, delta))
    a = sum(((int(tape[v]) & 1) << v) for v in range(nvars))
    pp = bits_from(a, pv)
    qq = bits_from(a, qv)
    ok = pp * qq == N
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return ok, restored, pp, qq


def main() -> int:
    rng = random.Random(SEED)
    print("=" * 100)
    print("E101  THE STRENGTHENED FACTORING SEARCH")
    print("=" * 100)
    print(f"prereg {PREG.name}; C WalkSAT restarts {RESTARTS}, flips {MAX_FLIPS}, "
          f"noise {NOISE}%")
    rows = []
    for m in MS:
        while True:
            p = int(rng.randrange(1 << (m - 1), 1 << m)) | 1
            q = int(rng.randrange(1 << (m - 1), 1 << m)) | 1
            if p != q and isprime(p) and isprime(q):
                break
        N = p * q
        cnf, pv, qv = build_multiplier(N, m)
        cnf_path = HERE / f"_e101_{N}.cnf"
        write_cnf(cnf, cnf_path)
        t0 = time.time()
        sol = pycosat.solve(cnf.clauses)
        py_dt = time.time() - t0
        py_ok = False
        if sol != "UNSAT":
            sset = set(x for x in sol if x > 0)
            aa = sum(1 << (v - 1) for v in sset)
            pp = bits_from(aa, pv)
            qq = bits_from(aa, qv)
            py_ok = pp * qq == N
        t0 = time.time()
        try:
            proc = subprocess.run([str(BIN), str(cnf_path), str(RESTARTS),
                                   str(MAX_FLIPS), str(NOISE), "12345"],
                                  capture_output=True, text=True, timeout=300)
            out = proc.stdout.strip().splitlines()
            c_dt = time.time() - t0
        except subprocess.TimeoutExpired:
            out = ["fail timeout"]
            c_dt = time.time() - t0
        c_ok = False
        flips = []
        bits = ""
        restored = None
        factor_ok = None
        if out and out[0].startswith("success"):
            _, nflips, nvars = out[0].split()
            flips = list(map(int, out[2].split())) if len(out) > 2 and out[2].strip() else []
            bits = out[1].strip()
            c_ok = True
            factor_ok, restored, pp, qq = replay(cnf, pv, qv, N, bits, flips)
        rows.append({"m": m, "N": N, "p": p, "q": q,
                     "vars": cnf.n, "clauses": len(cnf.clauses),
                     "pycosat_ok": py_ok, "pycosat_s": py_dt,
                     "c_success": c_ok, "c_flips": len(flips),
                     "c_s": c_dt, "replay_factor_ok": factor_ok,
                     "replay_restored": restored})
        print(f"m={m} N={N} p={p} q={q} vars={cnf.n} clauses={len(cnf.clauses)} "
              f"pycosat={py_ok} ({py_dt:.3f}s) C={c_ok} flips={len(flips)} "
              f"({c_dt:.1f}s) replay_factor={factor_ok} restore={restored}")

    checks = []
    checks.append(("C1 pycosat solves every CNF and the factor verifies",
                   all(r["pycosat_ok"] for r in rows)))
    checks.append(("C2 the strengthened C search solves m=4",
                   any(r["c_success"] for r in rows if r["m"] == 4)))
    checks.append(("C3 every replay verifies the factor and restores bit-exactly",
                   all((r["replay_factor_ok"] and r["replay_restored"])
                       for r in rows if r["c_success"])))
    checks.append(("C4 the C profile is recorded for m=4..8",
                   len(rows) == len(MS)))
    checks.append(("C5 if m=4 fails, the constraint is CDCL-easy and the heuristic is the wall",
                   all(r["pycosat_ok"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E101_strong_factor.json").write_text(json.dumps(out, indent=2))
    print("wrote E101_strong_factor.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
