"""E232: the QROM lookup cost for the windowed multiplier.

FRAME: readout

OFF-FRAME: a gate-cost table. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E232_qrom_cost.py
HARDWARE_DEPENDENCY: none

Prices the windowed k-bit multiplier with an explicit QROM data load of 2^k*n CNOTs per
window, a 4*2^k CCX decoder, and a 2n CCX conditional add, for k=1..5 at n=2048.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "E232_qrom_cost.json"
N = 2048
STEPS = 3084
A = 3.0e10


def main() -> int:
    rows = []
    for k in range(1, 6):
        windows = (N + k - 1) // k
        load = (1 << k) * N
        dec = (1 << k) * 4
        add = 2 * N
        per_mul = windows * (load + dec + add)
        traj = STEPS * 2 * per_mul
        rows.append({"k": k, "windows": windows, "load_cnot": load,
                     "decoder_ccx": dec, "add_ccx": add,
                     "per_mul": per_mul, "trajectory": traj,
                     "ratio_a": traj / A})
        print(f"k={k} windows={windows} traj={traj:.3e} ({traj/A:.2f}x A)")
    OUT.write_text(json.dumps({"n": N, "steps": STEPS, "design_a": A,
                               "rows": rows}, indent=2))
    print(f"wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
