"""E228: the workspace ledger for the gate-level lazy reduction.

FRAME: readout

OFF-FRAME: a resource ledger. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E228_workspace_ledger.py
HARDWARE_DEPENDENCY: none (host CPU)

Computes the logical and physical qubit cost of the 2n+2 tape and the scratch
layout 3n+b+2 at n=2048, using the d=29 rotated patch and the Design A overhead.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "E228_workspace_ledger.json"
N = 2048
B = 9
DESIGN_A = 13.14e6
RUNTIME = 57.5
PATCH = 2 * 29 ** 2 - 1


def main() -> int:
    base = 2 * N + 2
    scratch = 3 * N + B + 2
    bare_a = base * PATCH
    overhead = DESIGN_A / bare_a
    bare_s = scratch * PATCH
    out = {
        "n": N, "b": B,
        "logical_2n2": base, "logical_with_scratch": scratch,
        "d29_patch": PATCH,
        "bare_2n2": bare_a, "design_a_physical": DESIGN_A,
        "overhead_factor": overhead,
        "bare_with_scratch": bare_s,
        "physical_with_scratch": bare_s * overhead,
        "runtime_h_2n2": RUNTIME,
        "runtime_h_scratch_estimate": RUNTIME * scratch / base,
        "delta_logical": scratch - base,
        "delta_physical": bare_s * overhead - DESIGN_A,
    }
    OUT.write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
