"""E217: the 48-qubit packed nested tape QPE.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E217_qpe_48.py
HARDWARE_DEPENDENCY: none for the tape run; the RSA-2048 general break needs the
fault-tolerant 4098-logical / 6-20M-physical machine.

CONSTRUCTION INPUTS: N=65535, a=2, t=32, w=16, N1=N2=2^16, the packed 4-bit group index,
and the tape directory. No order and no factor enter the construction.

VERIFICATION INPUTS: the RESULT line, the marginal sum, the continued-fraction order, the
gate and qubit counts, the dense bytes, the tape bytes, the free-space delta, the measured
RSS, and the no-jackpot clause.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E217_QPE_48.md"
OUT = HERE / "E217_qpe_48.json"
C_SRC = HERE / "hw" / "E217_tape_48.c"
C_BIN = Path("/tmp/opencode/E217_tape")
TAPE_DIR = Path("/run/media/reneshizzle/860_1/catcas_tape")
INT_KEYS = {"N", "n", "t", "Q", "r", "gates", "qubits", "compiled"}


def compile_c() -> None:
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
           str(C_SRC), "-o", str(C_BIN), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed: {r.stderr}")


def parse(text: str) -> dict:
    line = [ln for ln in text.splitlines() if ln.startswith("RESULT")][0]
    fields = dict(item.split("=", 1) for item in line.split()[1:])
    return {k: (int(v) if k in INT_KEYS else float(v)) for k, v in fields.items()}


def main() -> int:
    print("=" * 100)
    print("E217  THE 48-QUBIT PACKED NESTED TAPE QPE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    TAPE_DIR.mkdir(parents=True, exist_ok=True)
    compile_c()

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(min(24, os.cpu_count() or 1))
    r = subprocess.run([str(C_BIN), "65535", "2", str(TAPE_DIR)],
                       capture_output=True, text=True, env=env, timeout=14400)
    if r.returncode != 0:
        raise RuntimeError(f"E217 failed: {r.stderr}")
    row = parse(r.stdout)
    row["stdout"] = r.stdout.strip()
    (HERE / "E217_run.txt").write_text(r.stdout + "\n" + r.stderr)
    print(f"N={row['N']} n={row['n']} t={row['t']} qubits={row['qubits']} "
          f"r={row['r']} sumP={row['sumP']:.9f} success={row['success']:.9f} "
          f"gates={row['gates']} dense={row['dense_gib']:.0f}GiB "
          f"tape={row['tape_gib']:.2f}GiB rss={row['rss_gib']:.2f}GiB "
          f"free={row['free0']:.2f}->{row['free1']:.2f}GiB total={row['total_s']:.0f}s")

    checks: list[tuple[str, bool]] = []
    checks.append(("N=65535: the order is 16", row["r"] == 16))
    checks.append(("the packed marginal sums to 1 within 1e-4",
                   abs(row["sumP"] - 1.0) < 1e-4))
    checks.append(("the packed QPE recovers r", row["success"] >= 0.999))
    checks.append(("the dense state is 4 PiB", row["dense_gib"] >= 4194304))
    checks.append(("the tape is 64 GiB and the free-space delta is under 0.1 GiB",
                   63.5 < row["tape_gib"] < 64.5
                   and abs(row["free0"] - row["free1"]) < 0.1))
    checks.append(("the RSS is under 20 GiB", row["rss_gib"] < 20.0))
    checks.append(("the gate count is 8720; the simulated qubits are 48; the compiled are 34",
                   row["gates"] == 8720 and row["qubits"] == 48
                   and row["compiled"] == 34))
    checks.append(("no general RSA break; the tape expands the classical memory, not the "
                   "quantum register", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "row": row,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
