"""E235: the surface-code CNOT-load budget for the k=4 QROM.

FRAME: readout

OFF-FRAME: a budget model from measured memory scaling. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E235_surface_cnot.py
HARDWARE_DEPENDENCY: none for the model; the machine is required for sampling

The CNOT schedule is modeled as one code cycle per CNOT with the memory logical error
per cycle. The p=0.002 surface-code fit from E222 gives the d=29 logical error at p=5e-4
and p=1e-3; the k=4 load is 1.035e11 CNOTs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT = json.loads((HERE / "E222_stim_budget.json").read_text())["p_0.002_fit"]
OUT = HERE / "E235_surface_cnot.json"
CNOT = 1.035e11
D = 29
CYCLE_US = 1.0


def p_l(p: float) -> float:
    a0 = math.exp(FIT["intercept"])
    lam = math.exp(FIT["slope"])
    return a0 * (p / 0.002) ** ((D + 1) / 2) * lam ** D


def main() -> int:
    rows = []
    for p in (5e-4, 1e-3, 2e-3):
        pl = p_l(p)
        err = CNOT * pl
        serial_days = CNOT * D * CYCLE_US * 1e-6 / 86400
        parallel_days = serial_days / 2048
        rows.append({"p": p, "p_L_d29": pl, "cnot_error": err,
                     "serial_days": serial_days, "parallel_days": parallel_days})
        print(f"p={p:g} p_L(d29)={pl:.3e} cnot_error={err:.3e} "
              f"serial={serial_days:.1f}d parallel={parallel_days:.3f}d")
    ok = all(r["cnot_error"] <= 0.127 for r in rows if r["p"] <= 1e-3)
    print(f"CNOT load error under the 0.127 budget: {ok}")
    OUT.write_text(json.dumps({"cnot": CNOT, "d": D, "rows": rows,
                               "under_budget": ok}, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
