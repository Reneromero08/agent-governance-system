#!/usr/bin/env python3
"""candidate_template.py - Starter template for fast Wall-2 moonshot candidates.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_0_baseline_template
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED

Copy this template into moonshot_core/candidates/<branch_name>.py (< 150 lines)
and implement ONE OR MORE of:
  - solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter) -> (q, final_tape)
  - solve_tall_skinny_treeeval(leaves, height, b, node_fn, meter) -> root_val
  - solve_coupled_2tape_nonoblivious(t0, t1, steps, s5, meter) -> (q, final_t0, final_t1)

Run against the immutable oracle in < 2 seconds:
  systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
    /usr/bin/python3 moonshot_core/core_wall2_harness.py moonshot_core/candidate_template.py
"""
from __future__ import annotations

from typing import Any, Sequence, Tuple


def solve_balanced_s5_pingpong(
    init_bits: Sequence[int],
    t_sweeps: int,
    s5: Any,
    meter: Any,
) -> Tuple[int, Tuple[int, ...]]:
    """Baseline O(w) = O(sqrt(T)) direct simulation (honestly PRUNED by harness)."""
    w = len(init_bits)
    meter.alloc_reg(w + 7)
    tape = list(init_bits)
    q = s5.id_elem
    for r in range(t_sweeps):
        if r % 2 == 0:
            for c in range(w):
                q, tape[c] = s5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                q, tape[c] = s5.step_rl(q, tape[c])
    meter.free_reg(w + 7)
    return q, tuple(tape)
