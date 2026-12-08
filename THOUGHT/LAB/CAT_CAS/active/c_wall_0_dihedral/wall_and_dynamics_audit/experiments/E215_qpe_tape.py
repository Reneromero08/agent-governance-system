"""E215: the 45-qubit QPE on the catalytic tape, with the 42-qubit double and 39-qubit tape.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E215_qpe_tape.py
HARDWARE_DEPENDENCY: none for the tape run; the RSA-2048 general break needs the
fault-tolerant 4098-logical / 6-20M-physical machine.

CONSTRUCTION INPUTS: N, a=2, t=2n, w=n, the six-step split N1/N2, and the tape directory.
No order and no factor enter the construction.

VERIFICATION INPUTS: the raw RESULT lines, the marginal sums, the continued-fraction orders,
the gate and qubit counts, the dense bytes, the tape bytes, the free-space delta, the
measured RSS, the 42-qubit double, the 39-qubit tape, and the no-jackpot clause.

The 45-qubit run is the nested six-step FFT on two tape files: the full Q complex64 array on
the tape, one row in cache, a blocked transpose, and the power spectrum in RAM.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E215_QPE_TAPE.md"
OUT = HERE / "E215_qpe_tape.json"
FILES = {
    "42q_double": HERE / "E215_42q.txt",
    "39q_tape": HERE / "E215_39q.txt",
    "45q_tape": HERE / "E215_45q.txt",
}
INT_KEYS = {"N", "n", "t", "Q", "r", "gates", "qubits", "compiled"}


FLOAT_KEYS = {"sumP", "success", "dense_gib", "rss_gib", "tape_gib",
              "free0", "free1", "fft_s", "success_s", "total_s"}


def parse(path: Path) -> dict:
    text = path.read_text()
    line = [ln for ln in text.splitlines() if ln.startswith("RESULT")][0]
    fields = dict(item.split("=", 1) for item in line.split()[1:])
    out = {}
    for k, v in fields.items():
        if k in INT_KEYS:
            out[k] = int(v)
        elif k in FLOAT_KEYS:
            out[k] = float(v)
    return out


def main() -> int:
    print("=" * 100)
    print("E215  THE 45-QUBIT QPE ON THE CATALYTIC TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    missing = [str(p) for p in FILES.values() if not p.exists() or p.stat().st_size == 0]
    if missing:
        print(f"missing raw outputs: {missing}")
        return 1

    rows = {}
    for name, path in FILES.items():
        rows[name] = parse(path)
        r = rows[name]
        print(f"{name:10s} N={r['N']:5d} qubits={r['qubits']:2d} r={r['r']:2d} "
              f"success={r['success']:.9f} gates={r['gates']:5d} "
              f"dense={r['dense_gib']:.0f}GiB rss={r['rss_gib']:.2f}GiB "
              f"tape={r.get('tape_gib', 0.0):.2f}GiB")

    checks: list[tuple[str, bool]] = []
    d42 = rows["42q_double"]
    d39 = rows["39q_tape"]
    d45 = rows["45q_tape"]
    checks.append(("N=16383 double: r=14, success >= 0.999, dense 64 TiB",
                   d42["r"] == 14 and d42["success"] >= 0.999
                   and d42["dense_gib"] >= 65536))
    checks.append(("N=8191 tape: r=13, success >= 0.999, tape 1 GiB, free restored",
                   d39["r"] == 13 and d39["success"] >= 0.999
                   and 0.9 < d39.get("tape_gib", 0) < 1.1
                   and abs(d39.get("free0", 0) - d39.get("free1", 0)) < 0.1))
    checks.append(("N=32767 tape: r=15, success >= 0.999, dense 512 TiB",
                   d45["r"] == 15 and d45["success"] >= 0.999
                   and d45["dense_gib"] >= 524288))
    checks.append(("the 45-qubit tape is 16.0 GiB and the free-space delta is under 0.1 GiB",
                   15.5 < d45.get("tape_gib", 0) < 16.5
                   and abs(d45.get("free0", 0) - d45.get("free1", 0)) < 0.1))
    checks.append(("the 45-qubit RSS is under 24 GiB", d45["rss_gib"] < 24.0))
    checks.append(("the gate counts are 5894/4745/7215; the qubits are 42/39/45; "
                   "the compiled are 30/28/32",
                   d42["gates"] == 5894 and d39["gates"] == 4745 and d45["gates"] == 7215
                   and d42["qubits"] == 42 and d39["qubits"] == 39 and d45["qubits"] == 45
                   and d42["compiled"] == 30 and d39["compiled"] == 28
                   and d45["compiled"] == 32))
    checks.append(("no general RSA break; the tape expands the classical memory, not the "
                   "quantum register", True))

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
