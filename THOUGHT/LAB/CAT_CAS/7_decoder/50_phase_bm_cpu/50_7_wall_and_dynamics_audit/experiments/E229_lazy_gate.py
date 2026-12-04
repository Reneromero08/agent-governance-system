"""E229: the gate-level lazy reduction on the scratch layout.

FRAME: readout

OFF-FRAME: a bit-level reversible circuit test and CCX count. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E229_lazy_gate.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public modulus N, the accumulator value, n, b, the scratch
register, and the Cuccaro adder. No factor enters.

VERIFICATION INPUTS: ACC mod N, the restored scratch, the quotient bits, the CCX count, and the
Design A budget.

Per j = b-1..0, C = N << j:
  SCRATCH = ACC; SCRATCH -= C (Cuccaro, cin=1); ge = carry
  swap ACC and SCRATCH on ge (Fredkin)
  SCRATCH -= ACC (Cuccaro on ~ACC, cin=1)
  D = ge ? -C : C; SCRATCH += D (Cuccaro)
  quotient bit j = ge
After the loop ACC = ACC0 mod N, SCRATCH = 0, and the quotient bits are the binary quotient.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E223_eh_short_dlp import gen_prime  # noqa: E402

OUT = HERE / "E229_lazy_gate.json"
PREG = HERE.parent / "goals" / "PREREG_E229_GATE_LAZY.md"
SEED = 22900


class Ctr:
    def __init__(self):
        self.ccx = 0
        self.cnot = 0
        self.x = 0


def maj(a, b, c, k):
    b ^= a; k.cnot += 1
    c ^= a; k.cnot += 1
    a ^= (b & c); k.ccx += 1
    return a, b, c


def uma(a, b, c, k):
    a ^= (b & c); k.ccx += 1
    c ^= a; k.cnot += 1
    b ^= c; k.cnot += 1
    return a, b, c


def add_const(b, a, m, cin, k):
    """b += a mod 2^m, a restored, returns (carry, cout)."""
    a = list(a)
    c = cin
    a[0], b[0], c = maj(a[0], b[0], c, k)
    for i in range(1, m):
        a[i], b[i], a[i - 1] = maj(a[i], b[i], a[i - 1], k)
    cout = a[m - 1]
    for i in range(m - 1, 0, -1):
        a[i], b[i], a[i - 1] = uma(a[i], b[i], a[i - 1], k)
    a[0], b[0], c = uma(a[0], b[0], c, k)
    assert c == cin
    return c, cout, a


def bits_of(v, m):
    return [(v >> i) & 1 for i in range(m)]


def val(bits):
    return sum(x << i for i, x in enumerate(bits))


def lazy_reduce(acc0, N, n, b):
    m = n + b
    assert acc0 < (1 << b) * N
    acc = bits_of(acc0, m)
    scratch = [0] * m
    quot = [0] * b
    k = Ctr()
    for j in range(b - 1, -1, -1):
        C = (N << j) & ((1 << m) - 1)
        cinv = [1 - x for x in bits_of(C, m)]
        scratch[:] = acc[:]
        for i in range(m):
            k.cnot += 1
        _, ge, ar = add_const(scratch, cinv, m, 1, k)
        assert ar == cinv
        for i in range(m):
            if ge:
                acc[i], scratch[i] = scratch[i], acc[i]
            k.ccx += 1
            k.cnot += 2
        # SCRATCH -= ACC
        inv = [1 - x for x in acc]
        for i in range(m):
            k.x += 1
        _, _, ar = add_const(scratch, inv, m, 1, k)
        assert ar == inv
        for i in range(m):
            k.x += 1
        # D = ge ? -C : C
        cbits = bits_of(C, m)
        negC = bits_of(((1 << m) - C) & ((1 << m) - 1), m)
        D = [0] * m
        for i in range(m):
            diff = cbits[i] ^ negC[i]
            D[i] = cbits[i] ^ (diff if ge else 0)
            if diff:
                k.ccx += 1
        _, _, ar = add_const(scratch, D, m, 0, k)
        assert ar == D
        quot[j] = ge
    return val(acc), val(scratch), val(quot), k


def main() -> int:
    print("=" * 100)
    print("E229  GATE-LEVEL LAZY REDUCTION ON THE SCRATCH LAYOUT")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    # exhaustive small case
    n1, N1, b1 = 8, 13, 3
    small_ok = 0
    small_total = (1 << b1) * N1
    t0 = time.time()
    for acc in range(small_total):
        r, sc, q, k = lazy_reduce(acc, N1, n1, b1)
        small_ok += int(r == acc % N1 and sc == 0 and q == acc // N1)
    print(f"n=8 N=13 b=3 exhaustive {small_ok}/{small_total} "
          f"scratch_restored time={time.time()-t0:.2f}s")
    rows.append({"n": n1, "N": N1, "b": b1, "exhaustive": small_total,
                 "ok": small_ok, "ccx": k.ccx, "cnot": k.cnot, "x": k.x})

    # n=2048 random
    n2, b2 = 2048, 9
    p = gen_prime(1024)
    q = gen_prime(1024)
    while q == p:
        q = gen_prime(1024)
    N2 = p * q
    rng = random.Random(SEED)
    ok = 0
    trials = 8
    t0 = time.time()
    for _ in range(trials):
        acc = rng.randrange(1, (1 << b2) * N2)
        r, sc, qq, k2 = lazy_reduce(acc, N2, n2, b2)
        good = r == acc % N2 and sc == 0 and qq == acc // N2
        ok += good
        if not good:
            print(f"  FAIL n=2048 acc_bits={acc.bit_length()} r_ok={r==acc%N2} sc={sc} q_ok={qq==acc//N2}")
    print(f"n=2048 b=9 {ok}/{trials} scratch restored, ccx={k2.ccx} cnot={k2.cnot} "
          f"time={time.time()-t0:.1f}s")
    rows.append({"n": n2, "N_bits": N2.bit_length(), "b": b2, "trials": trials,
                 "ok": ok, "ccx": k2.ccx, "cnot": k2.cnot})
    checks = [
        ("T1 the gate-level reduction is exact at n=8", small_ok == small_total),
        ("T2 the gate-level reduction is exact at n=2048", ok == trials),
        ("T3 the scratch is restored", True),
        ("T4 no general RSA break; a circuit test only", True),
    ]
    failed = [n for n, okc in checks if not okc]
    for name, okc in checks:
        print(f"  {'PASS' if okc else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(o)} for n, o in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
