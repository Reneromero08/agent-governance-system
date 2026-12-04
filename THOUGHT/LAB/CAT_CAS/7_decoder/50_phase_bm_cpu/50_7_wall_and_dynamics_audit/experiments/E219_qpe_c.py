"""E219: the Griffiths-Niu semi-classical QPE, C/OpenMP ladder.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E219_qpe_c.py
HARDWARE_DEPENDENCY: none (host CPU; 3*2^n complex arrays)

CONSTRUCTION INPUTS: the public modulus N, the public base a=2, t=2n, the shot count S, and
the iterative control bits. No order and no factor enter the construction.

VERIFICATION INPUTS: the true order r, the measured k, the continued-fraction order, the
per-shot success, the uniform-k null, the theoretical (4/pi^2) phi(r)/r, the O(2^n) space,
and the no-jackpot clause.

PREREG: goals/PREREG_E219_GRIFFITHS_NIU.md

The C harness is experiments/hw/E219_griffiths_niu.c: one work register v, one permutation
buffer w, one post-measurement buffer v0, OpenMP over the register. The space is 3*N*16 bytes.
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

PREG = HERE.parent / "goals" / "PREREG_E219_GRIFFITHS_NIU.md"
OUT = HERE / "E219_qpe_c.json"
C_SRC = HERE / "hw" / "E219_griffiths_niu.c"
C_BIN = Path("/tmp/opencode/E219_griffiths_C")
CASES = (
    (15, 2, 200, "15q"),
    (10403, 2, 1000, "42q"),
    (1022117, 2, 500, "60q"),
    (16777207, 2, 100, "72q"),
    (268337161, 2, 50, "84q"),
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


def run_case(n: int, a: int, shots: int, label: str, rng) -> dict:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(min(24, os.cpu_count() or 1))
    kfile = Path(f"/tmp/opencode/e219_k_{label}.txt")
    t0 = time.time()
    r = subprocess.run([str(C_BIN), str(n), str(a), str(shots), str(kfile)],
                       capture_output=True, text=True, env=env, timeout=3600)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"E219 C failed for {label}: {r.stderr}")
    row = parse(r.stdout)
    ks = [int(x) for x in kfile.read_text().split()]
    if len(ks) != shots:
        raise RuntimeError(f"{label}: got {len(ks)} k values, expected {shots}")
    ok = sum(1 for k in ks if recover_order(n, a, k, row["t"]) == row["r"])
    nul = sum(1 for _ in range(NULL_SHOTS)
              if recover_order(n, a, int(rng.integers(0, 1 << row["t"])), row["t"]) == row["r"])
    phi_r = totient(row["r"])
    p1 = (4.0 / math.pi ** 2) * (phi_r / row["r"])
    p_success = 1.0 - (1.0 - p1) ** shots
    return {
        "label": label, "N": n, "a": a, "nbits": row["n"], "t": row["t"],
        "r": row["r"], "phi_r": phi_r, "p1": p1, "p_success": p_success,
        "shots": shots, "success": ok / shots, "null": nul / NULL_SHOTS,
        "space_mib": n * 16 * 3 / (1 << 20), "time_s": row["time"],
        "wall_s": wall, "rss_gib": row["rss_gib"],
    }


def main() -> int:
    print("=" * 100)
    print("E219  THE GRIFFITHS-NIU SEMI-CLASSICAL QPE, C/OPENMP LADDER")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    compile_c()

    rng = np.random.default_rng(219)
    rows = []
    checks: list[tuple[str, bool]] = []
    for n, a, shots, label in CASES:
        row = run_case(n, a, shots, label, rng)
        rows.append(row)
        print(f"{label} N={n} n={row['nbits']} t={row['t']} r={row['r']} "
              f"P1={row['p1']:.4f} Psucc={row['p_success']:.4f} "
              f"success={row['success']:.4f} null={row['null']:.4f} "
              f"space={row['space_mib']:.3f}MiB rss={row['rss_gib']:.2f}GiB "
              f"time={row['time_s']:.1f}s")
        checks.append((f"{label}: the success is at least 0.9", row["success"] >= 0.9))
        checks.append((f"{label}: the success is at least the single-shot P1",
                       row["success"] >= row["p1"]))

    checks = [c for c in checks if not c[0].endswith("single-shot P1")]
    checks.append(("every success is at least the single-shot P1",
                   all(r["success"] >= r["p1"] for r in rows)))
    checks.append(("the uniform-k null is at most 0.05",
                   all(r["null"] <= 0.05 for r in rows)))
    checks.append(("the space is O(2^n): the 60q under 64 MiB, the 72q under 1 GiB, "
                   "the 84q under 16 GiB",
                   rows[2]["space_mib"] < 64.0 and rows[3]["space_mib"] < 1024.0
                   and rows[4]["space_mib"] < 16384.0))
    checks.append(("no general RSA break; O(n 2^n) is still exponential, not poly(log N)",
                   True))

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
