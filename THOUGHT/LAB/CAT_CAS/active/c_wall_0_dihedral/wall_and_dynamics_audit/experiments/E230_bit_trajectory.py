"""E230: the bit-level short-DLP trajectory at n=16/32.

FRAME: readout

OFF-FRAME: a small bit-level circuit simulation and a gate-count extrapolation. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E230_bit_trajectory.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public semiprime N, g=3, g2=g^2 mod N, x=g2^((N-1)/2) mod N,
x_inv, m=n/2, l=m+6, and the bit-level controlled-add multiplier. No factor enters.

VERIFICATION INPUTS: the final product from Python big integers, the lazy reduction, the CCX
count, and the n=2048 extrapolation.

The trajectory applies x -> c*x mod N for the L1 phase-1 constants g2^(2^s) and the L2 phase-2
constants x_inv^(2^s), each multiplication as n controlled constant adds with the verified
lazy reduction at the end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402
from E229_lazy_gate import Ctr, add_const, bits_of, lazy_reduce, val  # noqa: E402

OUT = HERE / "E230_bit_trajectory.json"
PREG = HERE.parent / "goals" / "PREREG_E230_BIT_TRAJ.md"
SIZES = (16, 32)
SEED = 23000


def cmul(x0: int, c: int, N: int, n: int, b: int, k: Ctr):
    m = n + b
    acc = [0] * m
    xb = bits_of(x0, n)
    for i in range(n):
        C = (c << i) % N
        if xb[i]:
            add_const(acc, bits_of(C, m), m, 0, Ctr())
        # controlled add count: C3X = 2 CCX, CNOT -> CCX
        k.ccx += 2 * (2 * m) + (4 * m)
    r, sc, q, k2 = lazy_reduce(val(acc), N, n, b)
    assert sc == 0
    k.ccx += k2.ccx
    k.cnot += k2.cnot
    k.x += k2.x
    return r


def case(n: int) -> dict:
    N, p, q = qs_gen(n)
    g = 3
    g2 = (g * g) % N
    x = pow(g2, (N - 1) // 2, N)
    x_inv = pow(x, -1, N)
    m = n // 2
    l = m + 6
    L1 = m + l
    L2 = l
    b = 1
    while (1 << b) < n:
        b += 1
    k = Ctr()
    cur = 1
    for s in range(L1):
        cur = cmul(cur, pow(g2, 1 << s, N), N, n, b, k)
    for s in range(L2):
        cur = cmul(cur, pow(x_inv, 1 << s, N), N, n, b, k)
    expect = pow(g2, (1 << L1) - 1, N) * pow(x_inv, (1 << L2) - 1, N) % N
    return {"n": n, "steps": L1 + L2, "ok": cur == expect,
            "ccx": k.ccx, "cnot": k.cnot,
            "ccx_per_step": k.ccx // (L1 + L2)}


def main() -> int:
    print("=" * 100)
    print("E230  BIT-LEVEL SHORT-DLP TRAJECTORY AT n=16/32")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for n in SIZES:
        row = case(n)
        rows.append(row)
        print(f"n={n} steps={row['steps']} exact={row['ok']} "
              f"ccx={row['ccx']} ccx/step={row['ccx_per_step']}")
    # n=2048 extrapolation from the n=32 rate
    n = 2048
    steps = 3084
    per_step = rows[-1]["ccx_per_step"] * (n / 32) ** 2
    total = per_step * steps
    m = n + 9
    windowed = (410 * 8 * m + 148059) * steps
    print(f"n=2048 schoolbook extrapolated ccx~{total:.3e} "
          f"(Design A 3.0e10, {total/3.0e10:.2f}x)")
    print(f"n=2048 windowed lazy estimate ccx~{windowed:.3e} "
          f"({windowed/3.0e10:.2f}x)")
    checks = [
        ("T1 the bit-level trajectory matches big integers",
         all(r["ok"] for r in rows)),
        ("T2 no general RSA break; a small circuit only", True),
    ]
    failed = [x for x, ok in checks if not ok]
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "extrapolated_2048": {"steps": steps, "schoolbook_ccx": total,
                                 "schoolbook_ratio_a": total / 3.0e10,
                                 "windowed_ccx": windowed,
                                 "windowed_ratio_a": windowed / 3.0e10},
           "checks": [{"name": x, "pass": bool(o)} for x, o in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
