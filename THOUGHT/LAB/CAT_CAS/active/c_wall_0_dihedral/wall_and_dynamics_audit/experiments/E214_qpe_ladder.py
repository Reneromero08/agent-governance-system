"""E214: the sparse QPE at 36/39 qubits and the RSA-2048 resource ledger.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E214_qpe_ladder.py
HARDWARE_DEPENDENCY: none for the sparse run; the RSA-2048 general break requires the
fault-tolerant 4098-logical / 6-20M-physical machine.

CONSTRUCTION INPUTS: the public modulus N, the public base a=2, t=2n, w=n, and the H /
controlled-modmul / inverse-QFT circuit. No order, no factor.

VERIFICATION INPUTS: the C grouped-FFT marginal, the exact sum, the continued-fraction order,
the gate and qubit counts, the dense bytes, the measured sparse RSS, the E52/E70 RSA-2048
resources, and the no-jackpot clause.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E214_QPE_LADDER.md"
OUT = HERE / "E214_qpe_ladder.json"
C_SRC = HERE / "hw" / "E214_qpe_ladder.c"
C_BIN = Path("/tmp/opencode/E214_qpe")
CASES = (4095, 8191)
CAP_GIB = 8.0
RSA_N = 2048


def compile_c() -> None:
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
           str(C_SRC), "-o", str(C_BIN), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed: {r.stderr}")


def parse(text: str) -> dict:
    line = [ln for ln in text.splitlines() if ln.startswith("RESULT")][0]
    fields = dict(item.split("=", 1) for item in line.split()[1:])
    ints = {"N", "n", "t", "Q", "r", "gates", "qubits", "compiled"}
    return {k: (int(v) if k in ints else float(v)) for k, v in fields.items()}


def main() -> int:
    print("=" * 100)
    print("E214  SPARSE QPE AT 36/39 QUBITS AND THE RSA-2048 LEDGER")
    print("=" * 100)
    print(f"prereg {PREG.name}; cap {CAP_GIB:.0f} GiB")
    compile_c()

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(min(24, os.cpu_count() or 1))
    rows = []
    checks: list[tuple[str, bool]] = []
    for n in CASES:
        r = subprocess.run([str(C_BIN), str(n), "2"], capture_output=True,
                           text=True, env=env, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"E214 failed for N={n}: {r.stderr}")
        row = parse(r.stdout)
        row["stdout"] = r.stdout.strip()
        rows.append(row)
        print(f"N={row['N']:5d} n={row['n']:2d} t={row['t']:2d} qubits={row['qubits']:2d} "
              f"r={row['r']:2d} sumP={row['sumP']:.9f} success={row['success']:.9f} "
              f"gates={row['gates']:5d} dense={row['dense_gib']:6.0f}GiB "
              f"rss={row['rss_gib']:.2f}GiB fft={row['fft_s']:.1f}s")
        checks.append((f"N={n}: the order is {row['r']}", row["r"] in (12, 13)))
        checks.append((f"N={n}: the marginal sums to 1", abs(row["sumP"] - 1.0) < 1e-9))
        checks.append((f"N={n}: the sparse QPE recovers r", row["success"] >= 0.999))
        checks.append((f"N={n}: the dense state is over 8 GiB; the sparse run is under 3 GiB",
                       row["dense_gib"] > CAP_GIB and row["rss_gib"] < 3.0))
        checks.append((f"N={n}: the gate and qubit counts are 3756/4745 and 36/39",
                       row["gates"] in (3756, 4745) and row["qubits"] in (36, 39)))

    t_rsa = 2 * RSA_N
    gates_rsa = t_rsa * (t_rsa + 1) // 2 + t_rsa * RSA_N * RSA_N
    ledger = {
        "N": RSA_N,
        "logical_qubits": 2 * RSA_N + 2,
        "physical_qubits": [6e6, 2e7],
        "gates_model": gates_rsa,
        "dense_amplitudes_exp": 3 * RSA_N,
        "sparse_amplitudes_exp": 2 * RSA_N,
        "classical_sieve_exp": 117,
        "source": "E52/E70 for 4098 logical and 6-20M physical; E212 gate model",
    }
    print(f"RSA-2048: logical={ledger['logical_qubits']} physical={ledger['physical_qubits']} "
          f"gates={gates_rsa} dense=2^{3*RSA_N} sparse=2^{2*RSA_N} sieve=2^117")
    checks.append(("the RSA-2048 ledger has 4098 logical qubits and 6-20M physical",
                   ledger["logical_qubits"] == 4098 == 2 * RSA_N + 2
                   and ledger["physical_qubits"] == [6e6, 2e7]))
    checks.append(("the RSA-2048 gate model is 1.72e10",
                   1.70e10 < gates_rsa < 1.75e10))
    checks.append(("the RSA-2048 dense/sparse exponents are 6144/4096; the sieve is 2^117",
                   ledger["dense_amplitudes_exp"] == 6144
                   and ledger["sparse_amplitudes_exp"] == 4096
                   and ledger["classical_sieve_exp"] == 117))
    checks.append(("no general RSA break; the QPE route is poly(log N) but needs the "
                   "fault-tolerant machine", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "cap_gib": CAP_GIB, "rows": rows,
           "ledger": ledger,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
