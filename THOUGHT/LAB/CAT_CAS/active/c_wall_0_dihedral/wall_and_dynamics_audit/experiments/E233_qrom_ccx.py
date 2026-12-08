"""E233: the QROM lookup re-priced as CCX plus CNOT.

FRAME: readout

OFF-FRAME: a gate-cost table. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E233_qrom_ccx.py
HARDWARE_DEPENDENCY: none

The Design A budget is Toffolis. The QROM data load is CNOTs; E232 counted them
as CCX. This table separates the decoder/add CCX from the load CNOT and prices
the CNOT at weights 0.1, 0.5, 1.0.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "E233_qrom_ccx.json"
N = 2048
STEPS = 3084
A = 3.0e10


def main() -> int:
    rows = []
    for k in range(1, 6):
        windows = (N + k - 1) // k
        dec = (1 << k) * 4
        add = 2 * N
        load = (1 << k) * N
        per_mul_ccx = windows * (dec + add)
        traj_ccx = STEPS * 2 * per_mul_ccx
        traj_cnot = STEPS * 2 * windows * load
        row = {"k": k, "windows": windows, "dec_ccx": dec, "add_ccx": add,
               "per_mul_ccx": per_mul_ccx, "traj_ccx": traj_ccx,
               "ratio_a_ccx": traj_ccx / A, "traj_cnot": traj_cnot,
               "ratio_a_w01": (traj_ccx + 0.1 * traj_cnot) / A,
               "ratio_a_w05": (traj_ccx + 0.5 * traj_cnot) / A,
               "ratio_a_w1": (traj_ccx + traj_cnot) / A}
        rows.append(row)
        print(f"k={k} ccx={traj_ccx:.3e} ({row['ratio_a_ccx']:.2f}xA) "
              f"cnot={traj_cnot:.3e} w0.1={row['ratio_a_w01']:.2f}xA")
    OUT.write_text(json.dumps({"n": N, "steps": STEPS, "design_a": A,
                               "rows": rows}, indent=2))
    print(f"wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
