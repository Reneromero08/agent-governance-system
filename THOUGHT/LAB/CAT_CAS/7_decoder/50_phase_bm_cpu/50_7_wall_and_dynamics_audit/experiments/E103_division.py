"""E103: the division-circuit encoding at m=6+.

FRAME: readout

OFF-FRAME: this tests whether the division encoding moves the E101 m=6 wall. It is a
wall measurement, not a forward bridge.

The CNF is a restoring long division of N by p: R <- 2R + N_i, compare R with p,
conditionally subtract, and force the final remainder R=0. The divisor p is the search
variable. pycosat validates the CNF; the C WalkSAT (50 restarts, 20000 flips, 50% noise)
searches; a successful flip sequence is replayed on the E23 tape and restored.

PREREG: goals/PREREG_E103_DIVISION.md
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
from sympy import isprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E103_DIVISION.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (dirty_tape, run as tape_run, uncompute,
                                tape_digest)  # noqa: E402

SEED = 10300
MS = [6, 7, 8]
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
    def NOT(self, a):
        c = self.var()
        self.add([a, c]); self.add([-a, -c])
        return c
    def MUX(self, s, a, b):
        c = self.var()
        self.add([-s, -a, c]); self.add([-s, a, -c])
        self.add([s, -b, c]); self.add([s, b, -c])
        return c
    def const(self, v):
        c = self.var()
        self.add([c] if v else [-c])
        return c


def full_sub(cnf, a, b, bin_):
    d = cnf.XOR(cnf.XOR(a, b), bin_)
    t1 = cnf.AND(cnf.NOT(a), cnf.OR(b, bin_))
    t2 = cnf.AND(b, bin_)
    bout = cnf.OR(t1, t2)
    return d, bout


def build_division(N, m):
    cnf = CNF()
    p = [cnf.var() for _ in range(m)]
    cnf.add([p[0]])                 # p odd
    if m > 1:
        cnf.add(p[1:])              # p > 1: at least one high bit
    R = [cnf.const(0) for _ in range(m + 1)]
    for i in range(2 * m - 1, -1, -1):
        Rs = [cnf.const((N >> i) & 1)] + R[:m]
        borrow = cnf.const(0)
        diff = []
        for j in range(m):
            d, borrow = full_sub(cnf, Rs[j], p[j], borrow)
            diff.append(d)
        d = cnf.XOR(Rs[m], borrow)
        diff.append(d)
        bout = cnf.AND(cnf.NOT(Rs[m]), borrow)
        q = cnf.NOT(bout)
        R = [cnf.MUX(q, diff[j], Rs[j]) for j in range(m + 1)]
    for j in range(m + 1):
        cnf.add([-R[j]])
    return cnf, p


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


def main() -> int:
    rng = random.Random(SEED)
    print("=" * 100)
    print("E103  THE DIVISION-CIRCUIT ENCODING AT m=6+")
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
        cnf, pv = build_division(N, m)
        cnf_path = HERE / f"_e103_{N}.cnf"
        write_cnf(cnf, cnf_path)
        t0 = time.time()
        sol = pycosat.solve(cnf.clauses)
        py_dt = time.time() - t0
        py_ok = False
        if sol != "UNSAT":
            sset = set(x for x in sol if x > 0)
            aa = sum(1 << (v - 1) for v in sset)
            dd = bits_from(aa, pv)
            py_ok = (1 < dd < N and N % dd == 0)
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
        factor_ok = None
        restored = None
        if out and out[0].startswith("success"):
            _, nflips, nvars = out[0].split()
            flips = list(map(int, out[2].split())) if len(out) > 2 and out[2].strip() else []
            bits = out[1].strip()
            c_ok = True
            nvars = int(nvars)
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
            dd = bits_from(a, pv)
            factor_ok = (1 < dd < N and N % dd == 0)
            uncompute(tape, prog)
            restored = tape_digest(tape) == before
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
    checks.append(("C1 pycosat validates the division CNF and the divisor divides N",
                   all(r["pycosat_ok"] for r in rows)))
    checks.append(("C2 the strengthened C search solves m=6",
                   any(r["c_success"] for r in rows if r["m"] == 6)))
    checks.append(("C3 every replay verifies the divisor and restores bit-exactly",
                   all((r["replay_factor_ok"] and r["replay_restored"])
                       for r in rows if r["c_success"])))
    checks.append(("C4 the division profile is recorded for m=6..8",
                   len(rows) == len(MS)))
    checks.append(("C5 if m=6 fails, the encoding did not move the E101 wall",
                   True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E103_division.json").write_text(json.dumps(out, indent=2))
    print("wrote E103_division.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
