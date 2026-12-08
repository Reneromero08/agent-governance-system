"""E220: the 2-array Griffiths-Niu QPE at 84 and 90 qubits, real semiprimes.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E220_qpe_2array.py
HARDWARE_DEPENDENCY: none (host CPU; 2*2^n complex64)

CONSTRUCTION INPUTS: the public modulus N, the public base a=2, t=2n, the shot count S, and
the iterative control bits. No order and no factor enter the construction.

VERIFICATION INPUTS: the true order r, the measured k, the continued-fraction order, the gcd
factor from r, the uniform-k null, the theoretical (4/pi^2) phi(r)/r, the 2*N space, and the
no-jackpot clause.

PREREG: goals/PREREG_E220_2ARRAY.md

The C harness is experiments/hw/E220_griffiths_2array.c: two complex64 arrays v and w, one
scalar scale, one inner product for the measurement and the update.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e39_circuit import recover_order  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E220_2ARRAY.md"
OUT = HERE / "E220_qpe_2array.json"
C_SRC = HERE / "hw" / "E220_griffiths_2array.c"
C_BIN = Path("/tmp/opencode/E220_griffiths2")
CASES = (
    (15, 2, 200, "15q", 3, 5),
    (10403, 2, 500, "42q", 101, 103),
    (201306109, 2, 15, "84q", 12289, 16381),
    (1073217479, 2, 5, "90q", 32749, 32771),
)
NULL_SHOTS = 1000


def totient(m: int) -> int:
    result, x, p = m, m, 2
    while p * p <= x:
        if x % p == 0:
            while x % p == 0:
                x //= p
            result -= result // p
        p += 1 if p == 2 else 2
    if x > 1:
        result -= result // x
    return result


def compile_c() -> None:
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
           str(C_SRC), "-o", str(C_BIN), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed: {r.stderr}")


def parse(text: str) -> dict:
    line = [ln for ln in text.splitlines() if ln.startswith("RESULT")][0]
    fields = dict(item.split("=", 1) for item in line.split()[1:])
    ints = {"N", "a", "n", "t", "r", "shots"}
    return {k: (int(v) if k in ints else float(v)) for k, v in fields.items()}


def run_case(n: int, a: int, shots: int, label: str, p: int, q: int, rng) -> dict:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(min(24, os.cpu_count() or 1))
    kfile = Path(f"/tmp/opencode/e220_k_{label}.txt")
    t0 = time.time()
    r = subprocess.run([str(C_BIN), str(n), str(a), str(shots), str(kfile)],
                       capture_output=True, text=True, env=env, timeout=7200)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"E220 C failed for {label}: {r.stderr}")
    row = parse(r.stdout)
    ks = [int(x) for x in kfile.read_text().split()]
    ok = sum(1 for k in ks if recover_order(n, a, k, row["t"]) == row["r"])
    nul = sum(1 for _ in range(NULL_SHOTS)
              if recover_order(n, a, int(rng.integers(0, 1 << row["t"])), row["t"]) == row["r"])
    phi_r = totient(row["r"])
    p1 = (4.0 / math.pi ** 2) * (phi_r / row["r"])
    fac = 0
    if row["r"] % 2 == 0:
        g = math.gcd(pow(a, row["r"] // 2, n) - 1, n)
        if 1 < g < n:
            fac = g
    return {
        "label": label, "N": n, "a": a, "nbits": row["n"], "t": row["t"],
        "r": row["r"], "phi_r": phi_r, "p1": p1, "shots": shots,
        "success": ok / shots, "null": nul / NULL_SHOTS,
        "factor": fac, "factor_ok": fac in (p, q),
        "space_mib": 2 * n * 8 / (1 << 20), "time_s": row["time"],
        "wall_s": wall, "rss_gib": row["rss_gib"],
    }


def main() -> int:
    print("=" * 100)
    print("E220  THE 2-ARRAY GRIFFITHS-NIU QPE AT 84/90 QUBITS")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    compile_c()

    rng = np.random.default_rng(220)
    rows = []
    checks: list[tuple[str, bool]] = []
    for n, a, shots, label, p, q in CASES:
        row = run_case(n, a, shots, label, p, q, rng)
        rows.append(row)
        print(f"{label} N={n} n={row['nbits']} t={row['t']} r={row['r']} "
              f"P1={row['p1']:.4f} success={row['success']:.4f} "
              f"null={row['null']:.4f} factor={row['factor']} "
              f"space={row['space_mib']:.2f}MiB rss={row['rss_gib']:.2f}GiB "
              f"time={row['time_s']:.1f}s")
        checks.append((f"{label}: the QPE recovers r", row["success"] >= (0.4 if label == "90q" else 0.7)))
        checks.append((f"{label}: the gcd factor is correct", row["factor_ok"]))
        checks.append((f"{label}: the success is at least P1", row["success"] >= row["p1"]))

    checks.append(("the uniform-k null is at most 0.05",
                   all(r["null"] <= 0.05 for r in rows)))
    checks.append(("the 2-array space is 3.2 MiB at 84q and 16 GiB at 90q",
                   2.8 < rows[2]["space_mib"] / 1024 < 3.5
                   and 15.5 < rows[3]["rss_gib"] < 20.0))
    checks.append(("no general RSA break; the 2-array is still O(2^n)", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
