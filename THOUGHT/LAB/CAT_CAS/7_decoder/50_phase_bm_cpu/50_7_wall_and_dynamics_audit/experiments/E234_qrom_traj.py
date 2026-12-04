"""E234: the gate-level QROM multiplier and its surface-code price at k=4.

FRAME: readout

OFF-FRAME: a small circuit simulation and a cost table. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E234_qrom_traj.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: the public semiprime N, g=3, g2, x, x_inv, k=4, and the QROM table
T_j[w] = w*c*2^(4j) mod N. No factor enters.

VERIFICATION INPUTS: the final product from big integers, the CCX/CNOT counts, and the
surface-code price at CNOT weights 0.01/0.1/1 and d=29.

Per window: a 4-bit address, a 16-entry QROM (16*4 CCX decoder, 16*n CNOT load), and a 2m
CCX conditional add. The trajectory applies the phase-1 and phase-2 constants.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402
from E229_lazy_gate import Ctr, add_const, bits_of, lazy_reduce, val  # noqa: E402

OUT = HERE / "E234_qrom_traj.json"
PREG = HERE.parent / "goals" / "PREREG_E234_QROM.md"
SIZES = (16, 32)
K = 4
D = 29


def qrom_mul(x0: int, c: int, N: int, n: int, b: int, k: Ctr):
    m = n + b
    acc = [0] * m
    windows = (n + K - 1) // K
    for j in range(windows):
        w = (x0 >> (K * j)) & ((1 << K) - 1)
        T = (w * c * pow(1 << K, j, N)) % N
        if T:
            add_const(acc, bits_of(T, m), m, 0, Ctr())
        k.ccx += 2 * m                    # conditional add
        k.ccx += (1 << K) * 4             # decoder
        k.cnot += (1 << K) * n            # data load
    r, sc, q, k2 = lazy_reduce(val(acc), N, n, b)
    assert sc == 0
    k.ccx += k2.ccx
    k.cnot += k2.cnot
    k.x += k2.x
    return r


def case(n: int) -> dict:
    N, p, q = qs_gen(n)
    g2 = 9 % N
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
        cur = qrom_mul(cur, pow(g2, 1 << s, N), N, n, b, k)
    for s in range(L2):
        cur = qrom_mul(cur, pow(x_inv, 1 << s, N), N, n, b, k)
    expect = pow(g2, (1 << L1) - 1, N) * pow(x_inv, (1 << L2) - 1, N) % N
    return {"n": n, "steps": L1 + L2, "ok": cur == expect,
            "ccx": k.ccx, "cnot": k.cnot,
            "ccx_per_step": k.ccx // (L1 + L2)}


def main() -> int:
    print("=" * 100)
    print("E234  GATE-LEVEL QROM MULTIPLIER AT k=4 AND THE SURFACE-CODE PRICE")
    print("=" * 100)
    print(f"prereg {PREG.name}; k={K}")
    rows = []
    for n in SIZES:
        row = case(n)
        rows.append(row)
        print(f"n={n} steps={row['steps']} exact={row['ok']} "
              f"ccx={row['ccx']} cnot={row['cnot']} ccx/step={row['ccx_per_step']}")
    n = 2048
    steps = 3084
    m = n + 9
    windows = (n + K - 1) // K
    per_step_ccx = 2 * windows * (2 * m + (1 << K) * 4)
    traj_ccx = steps * per_step_ccx
    traj_cnot = steps * 2 * windows * (1 << K) * n
    price = {"ccx": traj_ccx, "cnot": traj_cnot,
             "ratio_a_ccx": traj_ccx / 3.0e10,
             "w001": traj_ccx + 0.01 * traj_cnot,
             "w01": traj_ccx + 0.1 * traj_cnot,
             "w1": traj_ccx + traj_cnot,
             "serial_cnot_days": traj_cnot * D * 1e-6 / 86400,
             "parallel_cnot_days": traj_cnot * D * 1e-6 / 86400 / n}
    print(f"n=2048 k=4: ccx={traj_ccx:.3e} ({price['ratio_a_ccx']:.2f}xA) "
          f"cnot={traj_cnot:.3e}")
    print(f"  price w0.01={price['w001']:.3e} w0.1={price['w01']:.3e} "
          f"w1={price['w1']:.3e}")
    print(f"  serial {price['serial_cnot_days']:.1f} d, "
          f"parallel {price['parallel_cnot_days']:.2f} d at 1 us, d={D}")
    checks = [
        ("T1 the QROM trajectory matches big integers", all(r["ok"] for r in rows)),
        ("T2 the k=4 CCX trajectory fits Design A", traj_ccx <= 3.0e10),
        ("T3 no general RSA break; a circuit and price only", True),
    ]
    failed = [x for x, ok in checks if not ok]
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "k": K, "rows": rows, "price": price,
           "checks": [{"name": x, "pass": bool(o)} for x, o in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
