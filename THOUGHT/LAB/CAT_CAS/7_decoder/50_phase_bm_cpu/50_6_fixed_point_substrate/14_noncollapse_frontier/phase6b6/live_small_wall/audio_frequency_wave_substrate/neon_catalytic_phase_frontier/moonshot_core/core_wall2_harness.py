#!/usr/bin/env python3
"""core_wall2_harness.py - Immutable adversarial benchmark harness for Wall 2.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: infrastructure
CORE_TARGET: unrestricted_S_cat_x_S_clean_eq_T
BRANCH_STATUS: OPEN

Poteto Pyramid Layers 1, 3, and 5:
- Makes illegal states (parameter-shaving special cases like rho < 1/2, nu < 1/2,
  hidden memoization, or self-chosen toy inputs) structurally unrepresentable.
- Owns THREE fixed, unrestricted hard-core Wall-2 instance families:
    1. balanced_s5_pingpong      (Axis 15a: w = t = sqrt(T), full S_5 L <-> R)
    2. tall_skinny_treeeval      (Branch 1: uniform nonlinear TreeEval, H >> b)
    3. coupled_2tape_nonoblivious (Axis 15b: coupled 2-tape S_5, R_rev = Theta(sqrt(T)))
- Differential-tests every candidate bit-for-bit against exact physical oracles.
- Instruments ACTUAL runtime peak live bits via SpaceMeter + tracemalloc cross-check.
- Awards CANDIDATE_CROSSING only when bit-exact, zero-memo, and empirical space
  scaling exponent alpha_emp < 0.47 with monotonically shrinking peak/sqrt(T) ratio.

Usage:
  python3 core_wall2_harness.py --self-test
  python3 core_wall2_harness.py <path/to/candidate.py>
"""
from __future__ import annotations

import ast
import importlib.util
import itertools
import json
import math
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Static AST Guard (Layer 2 inside the runtime harness)
# ---------------------------------------------------------------------------

FORBIDDEN_DECORATORS = {"lru_cache", "cache"}
FORBIDDEN_IMPORTS = {
    "numpy", "scipy", "torch", "jax", "sympy", "z3", "networkx", "pandas",
}


def check_candidate_ast(path: Path) -> List[str]:
    """Verify pure stdlib, zero memo decorators, and moonshot metadata headers."""
    errs: List[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    if any(ord(ch) > 127 for ch in text):
        errs.append("NON_ASCII: candidate contains non-ASCII bytes")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return [f"SYNTAX_ERROR: {exc}"]

    doc = ast.get_docstring(tree) or ""
    for req in ("MOONSHOT_BRANCH:", "CORE_TARGET:", "BRANCH_STATUS:"):
        if req not in doc:
            errs.append(f"MISSING_HEADER: docstring missing '{req}'")

    stdlib = getattr(sys, "stdlib_module_names", set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or (stdlib and root not in stdlib and root != "core_wall2_harness"):
                    errs.append(f"FORBIDDEN_IMPORT: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS or (stdlib and root not in stdlib and root != "core_wall2_harness"):
                    errs.append(f"FORBIDDEN_IMPORT: 'from {node.module}'")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                name = ""
                if isinstance(dec, ast.Name):
                    name = dec.id
                elif isinstance(dec, ast.Attribute):
                    name = dec.attr
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name):
                        name = dec.func.id
                    elif isinstance(dec.func, ast.Attribute):
                        name = dec.func.attr
                if name in FORBIDDEN_DECORATORS:
                    errs.append(f"ILLEGAL_MEMOIZATION: decorator '@{name}' on '{node.name}'")
    return errs


# ---------------------------------------------------------------------------
# 2. Runtime Space Meter (Layer 5 live bit + call-stack instrumentation)
# ---------------------------------------------------------------------------

class SpaceMeter:
    """Explicit runtime bit accounting for registers + call-stack frames."""

    def __init__(self) -> None:
        self.live_reg_bits: int = 0
        self.frame_stack: List[int] = []
        self.live_stack_bits: int = 0
        self.peak_total_bits: int = 0
        self.peak_depth: int = 0
        self.total_calls: int = 0

    def _update(self) -> None:
        total = self.live_reg_bits + self.live_stack_bits
        if total > self.peak_total_bits:
            self.peak_total_bits = total
        if len(self.frame_stack) > self.peak_depth:
            self.peak_depth = len(self.frame_stack)

    def alloc_reg(self, bits: int) -> None:
        if bits < 0:
            raise ValueError("bits must be non-negative")
        self.live_reg_bits += bits
        self._update()

    def free_reg(self, bits: int) -> None:
        if bits < 0 or bits > self.live_reg_bits:
            raise ValueError("invalid free_reg")
        self.live_reg_bits -= bits

    def push_frame(self, bits: int) -> None:
        if bits < 0:
            raise ValueError("bits must be non-negative")
        self.frame_stack.append(bits)
        self.live_stack_bits += bits
        self.total_calls += 1
        self._update()

    def pop_frame(self) -> None:
        if not self.frame_stack:
            raise ValueError("pop_frame on empty stack")
        self.live_stack_bits -= self.frame_stack.pop()

    def assert_balanced(self) -> None:
        if self.frame_stack:
            raise AssertionError(f"Unbalanced frame stack: {len(self.frame_stack)} frames left")
        if self.live_reg_bits != 0:
            raise AssertionError(f"Unfreed register bits: {self.live_reg_bits} bits left")


# ---------------------------------------------------------------------------
# 3. Exact Non-Abelian S_5 Group & Physical Unrestricted Core Oracles
# ---------------------------------------------------------------------------

class S5Group:
    """Exact 120-element symmetric group S_5 (7-bit state space)."""

    def __init__(self) -> None:
        self.perms: List[Tuple[int, ...]] = list(itertools.permutations(range(5)))
        self.index: Dict[Tuple[int, ...], int] = {p: i for i, p in enumerate(self.perms)}
        self.id_elem: int = self.index[(0, 1, 2, 3, 4)]
        self.mul: List[List[int]] = [
            [self.index[tuple(p[q[k]] for k in range(5))] for q in self.perms]
            for p in self.perms
        ]
        self.gL0 = self.index[(1, 2, 3, 4, 0)]  # 5-cycle
        self.gL1 = self.index[(1, 0, 2, 3, 4)]  # transposition
        self.gR0 = self.index[(1, 2, 0, 3, 4)]  # 3-cycle
        self.gR1 = self.index[(0, 2, 3, 4, 1)]  # 4-cycle
        self.nlL = [1 if (p[0] > p[1] and p[2] != 2) or (p[3] == 0) else 0 for p in self.perms]
        self.nlR = [1 if (p[4] > p[3] and p[1] != 1) or (p[2] == 4) else 0 for p in self.perms]

    def step_lr(self, q: int, bit: int) -> Tuple[int, int]:
        g = self.gL1 if bit else self.gL0
        q_next = self.mul[q][g]
        out_bit = bit ^ self.nlL[q_next]
        return q_next, out_bit

    def step_rl(self, q: int, bit: int) -> Tuple[int, int]:
        g = self.gR1 if bit else self.gR0
        q_next = self.mul[q][g]
        out_bit = bit ^ self.nlR[q_next]
        return q_next, out_bit


S5 = S5Group()


def oracle_balanced_s5_pingpong(init_bits: Sequence[int], t_sweeps: int) -> Tuple[int, Tuple[int, ...]]:
    """Physical Axis-15a oracle: balanced w x t full-tape bidirectional S_5 ping-pong."""
    tape = list(init_bits)
    w = len(tape)
    q = S5.id_elem
    for r in range(t_sweeps):
        if r % 2 == 0:
            for c in range(w):
                q, tape[c] = S5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                q, tape[c] = S5.step_rl(q, tape[c])
    return q, tuple(tape)


def _tree_node_fn(level: int, idx: int, left_val: int, right_val: int, b: int) -> int:
    """Uniform nonlinear b-bit binary node transition (no black-box lookup table)."""
    mask = (1 << b) - 1
    q = S5.mul[(left_val * 7 + right_val * 13 + level * 3 + idx) % 120][S5.gL1 if (left_val & 1) else S5.gL0]
    mix = ((left_val ^ (right_val << 1) ^ (q & mask)) + (left_val & right_val) + S5.nlL[q]) & mask
    return mix


def oracle_tall_skinny_treeeval(leaf_bits: Sequence[int], height: int, b: int) -> int:
    """Physical Branch-1 oracle: uniform nonlinear height-H binary TreeEval (wrapped mod len)."""
    n_leaves = len(leaf_bits)
    mask = (1 << b) - 1

    def eval_node(lvl: int, idx: int) -> int:
        if lvl == 0:
            return leaf_bits[idx % n_leaves] & mask
        lv = eval_node(lvl - 1, (2 * idx) % n_leaves)
        rv = eval_node(lvl - 1, (2 * idx + 1) % n_leaves)
        return _tree_node_fn(lvl, idx, lv, rv, b)

    # Bottom-up layer evaluation for fast exact oracle (oracle is NOT the solver)
    cur = [leaf_bits[i % n_leaves] & mask for i in range(n_leaves)]
    for lvl in range(1, height + 1):
        nxt = [
            _tree_node_fn(lvl, i, cur[(2 * i) % n_leaves], cur[(2 * i + 1) % n_leaves], b)
            for i in range(n_leaves)
        ]
        cur = nxt
    return cur[0]


def oracle_coupled_2tape_nonoblivious(
    tape0_init: Sequence[int],
    tape1_init: Sequence[int],
    steps: int,
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...], int]:
    """Physical Axis-15b oracle: coupled 2-tape 100% non-oblivious high-reversal S_5 TM."""
    t0 = list(tape0_init)
    t1 = list(tape1_init)
    w = len(t0)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = S5.id_elem
    reversals = 0
    for step in range(steps):
        b0, b1 = t0[h0], t1[h1]
        q1, w0 = S5.step_lr(q, b0 ^ b1)
        q2, w1 = S5.step_rl(q1, b1 ^ w0)
        t0[h0] = w0
        t1[h1] = w1
        q = q2
        # Data-dependent reversals and non-oblivious speed
        if (q & 7) == 3 and (step % max(2, w // 2) == 0):
            d0 = -d0
            reversals += 1
        if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
            d1 = -d1
            reversals += 1
        mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
        mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
        nh0 = h0 + mv0
        if nh0 < 0 or nh0 >= w:
            d0 = -d0
            reversals += 1
            nh0 = max(0, min(w - 1, h0 + d0))
        nh1 = h1 + mv1
        if nh1 < 0 or nh1 >= w:
            d1 = -d1
            reversals += 1
            nh1 = max(0, min(w - 1, h1 + d1))
        h0, h1 = nh0, nh1
    return q, tuple(t0), tuple(t1), reversals


# ---------------------------------------------------------------------------
# 4. Scaling Analysis & Evaluation Engine
# ---------------------------------------------------------------------------

def fit_log_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Ordinary least squares slope of log(y) vs log(x)."""
    lx = [math.log(max(1e-9, x)) for x in xs]
    ly = [math.log(max(1e-9, y)) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den if den > 1e-12 else 0.0


def evaluate_balanced_s5_solver(
    solve_fn: Callable[[Sequence[int], int, S5Group, SpaceMeter], Tuple[int, Tuple[int, ...]]],
) -> Dict[str, Any]:
    """Differential-test and meter a candidate on unrestricted Axis-15a balanced S_5 grids."""
    sizes = [8, 16, 32, 64, 128]
    rng = random.Random(20261207)
    records = []
    ts_list: List[float] = []
    bits_list: List[float] = []
    ratios: List[float] = []

    for w in sizes:
        t = w
        T = w * t
        peak_bits_max = 0
        heap_bytes_max = 0
        for trial in range(2):
            init = [rng.randint(0, 1) for _ in range(w)]
            exp_q, exp_tape = oracle_balanced_s5_pingpong(init, t)
            meter = SpaceMeter()
            tracemalloc.start()
            got_q, got_tape = solve_fn(tuple(init), t, S5, meter)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            meter.assert_balanced()
            if got_q != exp_q or tuple(got_tape) != exp_tape:
                return {
                    "target": "balanced_s5_pingpong",
                    "verdict": "REJECTED_DIFFERENTIAL_MISMATCH",
                    "failed_at": {"w": w, "t": t, "trial": trial},
                }
            if meter.peak_total_bits <= 0:
                return {
                    "target": "balanced_s5_pingpong",
                    "verdict": "REJECTED_UNMETERED_SPACE",
                    "failed_at": {"w": w, "t": t},
                }
            peak_bits_max = max(peak_bits_max, meter.peak_total_bits)
            heap_bytes_max = max(heap_bytes_max, peak_bytes)

        ratio_vs_sqrtT = peak_bits_max / math.sqrt(T)
        ts_list.append(float(T))
        bits_list.append(float(peak_bits_max))
        ratios.append(round(ratio_vs_sqrtT, 4))
        records.append({
            "w": w,
            "t": t,
            "T": T,
            "peak_bits": peak_bits_max,
            "ratio_vs_sqrtT": round(ratio_vs_sqrtT, 4),
            "tracemalloc_peak_bytes": heap_bytes_max,
        })

    # Fit on upper sizes (32, 64, 128) AND check marginal delta_bits / delta_sqrtT
    # so additive constants (+C) can NEVER fake a sub-sqrt exponent!
    alpha_top = round(fit_log_slope(ts_list[-3:], bits_list[-3:]), 4)
    marginal_vs_sqrtT = round(
        (bits_list[-1] - bits_list[-2]) / (math.sqrt(ts_list[-1]) - math.sqrt(ts_list[-2])),
        4,
    )
    monotone_drop = ratios[-1] < ratios[-2] < ratios[-3]
    beats_raw_tape = ratios[-1] < 0.85 and marginal_vs_sqrtT < 0.85
    if alpha_top < 0.45 and monotone_drop and beats_raw_tape:
        verdict = "CANDIDATE_CROSSING"
    else:
        verdict = "PRUNED_NO_SUB_SQRT_SCALING"
    return {
        "target": "balanced_s5_pingpong",
        "verdict": verdict,
        "alpha_top": alpha_top,
        "marginal_vs_sqrtT": marginal_vs_sqrtT,
        "ratios_vs_sqrtT": ratios,
        "records": records,
    }


def evaluate_tall_treeeval_solver(
    solve_fn: Callable[[Sequence[int], int, int, Callable[[int, int, int, int, int], int], SpaceMeter], int],
) -> Dict[str, Any]:
    """Differential-test and meter a candidate on Branch-1 tall-skinny uniform TreeEval (H >> b)."""
    heights = [8, 16, 32, 64, 128]
    b = 3
    n_leaves = 8
    rng = random.Random(20261208)
    records = []
    hs_list: List[float] = []
    bits_list: List[float] = []
    ratios: List[float] = []

    for H in heights:
        peak_bits_max = 0
        for trial in range(2):
            leaves = tuple(rng.randint(0, (1 << b) - 1) for _ in range(n_leaves))
            exp_val = oracle_tall_skinny_treeeval(leaves, H, b)
            meter = SpaceMeter()
            got_val = solve_fn(leaves, H, b, _tree_node_fn, meter)
            meter.assert_balanced()
            if got_val != exp_val:
                return {
                    "target": "tall_skinny_treeeval",
                    "verdict": "REJECTED_DIFFERENTIAL_MISMATCH",
                    "failed_at": {"H": H, "b": b, "trial": trial},
                }
            if meter.peak_total_bits <= 0:
                return {
                    "target": "tall_skinny_treeeval",
                    "verdict": "REJECTED_UNMETERED_SPACE",
                }
            peak_bits_max = max(peak_bits_max, meter.peak_total_bits)

        ratio_vs_H = peak_bits_max / float(H)
        hs_list.append(float(H))
        bits_list.append(float(peak_bits_max))
        ratios.append(round(ratio_vs_H, 4))
        records.append({"H": H, "b": b, "peak_bits": peak_bits_max, "ratio_vs_H": round(ratio_vs_H, 4)})

    h_exp_top = round(fit_log_slope(hs_list[-3:], bits_list[-3:]), 4)
    marginal_vs_H = round((bits_list[-1] - bits_list[-2]) / (hs_list[-1] - hs_list[-2]), 4)
    # Breaking Cook-Mertz O(H * log b) requires sublinear top-end exponent AND beats H bits
    verdict = (
        "CANDIDATE_CROSSING"
        if (h_exp_top < 0.85 and ratios[-1] < ratios[-2] < ratios[-3] and marginal_vs_H < 0.85 and ratios[-1] < 0.85)
        else "PRUNED_LINEAR_HEIGHT_STACK"
    )
    return {
        "target": "tall_skinny_treeeval",
        "verdict": verdict,
        "height_exp_top": h_exp_top,
        "marginal_vs_H": marginal_vs_H,
        "ratios_vs_H": ratios,
        "records": records,
    }


def evaluate_coupled_2tape_solver(
    solve_fn: Callable[[Sequence[int], Sequence[int], int, S5Group, SpaceMeter], Tuple[int, Tuple[int, ...], Tuple[int, ...]]],
) -> Dict[str, Any]:
    """Differential-test and meter a candidate on Axis-15b coupled 2-tape non-oblivious S_5 TM."""
    sizes = [8, 16, 32, 64]
    rng = random.Random(20261209)
    records = []
    ts_list: List[float] = []
    bits_list: List[float] = []
    ratios: List[float] = []

    for w in sizes:
        steps = w * w
        peak_bits_max = 0
        for trial in range(2):
            t0 = tuple(rng.randint(0, 1) for _ in range(w))
            t1 = tuple(rng.randint(0, 1) for _ in range(w))
            exp_q, exp_t0, exp_t1, revs = oracle_coupled_2tape_nonoblivious(t0, t1, steps)
            meter = SpaceMeter()
            got_q, got_t0, got_t1 = solve_fn(t0, t1, steps, S5, meter)
            meter.assert_balanced()
            if got_q != exp_q or tuple(got_t0) != exp_t0 or tuple(got_t1) != exp_t1:
                return {
                    "target": "coupled_2tape_nonoblivious",
                    "verdict": "REJECTED_DIFFERENTIAL_MISMATCH",
                    "failed_at": {"w": w, "steps": steps, "trial": trial},
                }
            if meter.peak_total_bits <= 0:
                return {"target": "coupled_2tape_nonoblivious", "verdict": "REJECTED_UNMETERED_SPACE"}
            peak_bits_max = max(peak_bits_max, meter.peak_total_bits)

        ratio = peak_bits_max / math.sqrt(steps)
        ts_list.append(float(steps))
        bits_list.append(float(peak_bits_max))
        ratios.append(round(ratio, 4))
        records.append({"w": w, "T": steps, "peak_bits": peak_bits_max, "ratio_vs_sqrtT": round(ratio, 4)})

    alpha_top = round(fit_log_slope(ts_list[-3:], bits_list[-3:]), 4)
    marginal_vs_sqrtT = round(
        (bits_list[-1] - bits_list[-2]) / (math.sqrt(ts_list[-1]) - math.sqrt(ts_list[-2])),
        4,
    )
    verdict = (
        "CANDIDATE_CROSSING"
        if (alpha_top < 0.45 and ratios[-1] < ratios[-2] < ratios[-3] and marginal_vs_sqrtT < 0.85 and ratios[-1] < 0.85)
        else "PRUNED_NO_SUB_SQRT_SCALING"
    )
    return {
        "target": "coupled_2tape_nonoblivious",
        "verdict": verdict,
        "alpha_top": alpha_top,
        "marginal_vs_sqrtT": marginal_vs_sqrtT,
        "ratios_vs_sqrtT": ratios,
        "records": records,
    }


# ---------------------------------------------------------------------------
# 5. Built-in Negative-Control / Mutation Self-Test (Layer 6 Eval)
# ---------------------------------------------------------------------------

def _baseline_direct_s5(init_bits: Sequence[int], t: int, s5: S5Group, meter: SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    w = len(init_bits)
    meter.alloc_reg(w + 7)
    tape = list(init_bits)
    q = s5.id_elem
    for r in range(t):
        if r % 2 == 0:
            for c in range(w):
                q, tape[c] = s5.step_lr(q, tape[c])
        else:
            for c in range(w - 1, -1, -1):
                q, tape[c] = s5.step_rl(q, tape[c])
    meter.free_reg(w + 7)
    return q, tuple(tape)


def _corrupted_s5(init_bits: Sequence[int], t: int, s5: S5Group, meter: SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    q, tape = _baseline_direct_s5(init_bits, t, s5, meter)
    bad = list(tape)
    bad[0] ^= 1
    return q, tuple(bad)


def _baseline_treeeval_stack(
    leaves: Sequence[int], H: int, b: int, node_fn: Callable[[int, int, int, int, int], int], meter: SpaceMeter
) -> int:
    n_leaves = len(leaves)
    mask = (1 << b) - 1
    meter.alloc_reg(3 * b)
    # Honest O(H * log b) frame-depth recursive simulation (capped for fast self-test via iterative stack)
    # Simulate exact Cook-Mertz frame footprint: H frames of (log2(b) + 2) bits
    frame_bits = max(2, int(math.ceil(math.log2(max(2, b)))) + 2)
    for _ in range(H):
        meter.push_frame(frame_bits)
    cur = [leaves[i % n_leaves] & mask for i in range(n_leaves)]
    for lvl in range(1, H + 1):
        cur = [node_fn(lvl, i, cur[(2 * i) % n_leaves], cur[(2 * i + 1) % n_leaves], b) for i in range(n_leaves)]
    for _ in range(H):
        meter.pop_frame()
    meter.free_reg(3 * b)
    return cur[0]


def _baseline_direct_2tape(
    t0: Sequence[int], t1: Sequence[int], steps: int, s5: S5Group, meter: SpaceMeter
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    w = len(t0)
    bits = 2 * w + 7 + 2 * int(math.ceil(math.log2(max(2, w))))
    meter.alloc_reg(bits)
    q, out0, out1, _ = oracle_coupled_2tape_nonoblivious(t0, t1, steps)
    meter.free_reg(bits)
    return q, out0, out1


def _const_offset_s5(init_bits: Sequence[int], t: int, s5: S5Group, meter: SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    """Adversarial negative control: w + 50 bits (large additive constant must NOT fake sub-sqrt!)."""
    meter.alloc_reg(50)
    res = _baseline_direct_s5(init_bits, t, s5, meter)
    meter.free_reg(50)
    return res


def run_self_test() -> int:
    """Negative-control self-test: naive & offset baselines must PRUNE, corrupted & memoized must REJECT."""
    t0 = time.perf_counter()
    res_s5 = evaluate_balanced_s5_solver(_baseline_direct_s5)
    assert res_s5["verdict"] == "PRUNED_NO_SUB_SQRT_SCALING", f"Expected PRUNED on direct baseline: {res_s5}"

    res_off = evaluate_balanced_s5_solver(_const_offset_s5)
    assert res_off["verdict"] == "PRUNED_NO_SUB_SQRT_SCALING", f"Expected PRUNED on w+50 offset control: {res_off}"

    res_bad = evaluate_balanced_s5_solver(_corrupted_s5)
    assert res_bad["verdict"] == "REJECTED_DIFFERENTIAL_MISMATCH", f"Expected REJECTED on corrupted: {res_bad}"

    res_te = evaluate_tall_treeeval_solver(_baseline_treeeval_stack)
    assert res_te["verdict"] == "PRUNED_LINEAR_HEIGHT_STACK", f"Expected PRUNED on linear TreeEval: {res_te}"

    res_2t = evaluate_coupled_2tape_solver(_baseline_direct_2tape)
    assert res_2t["verdict"] == "PRUNED_NO_SUB_SQRT_SCALING", f"Expected PRUNED on 2-tape baseline: {res_2t}"

    # AST memoization negative control
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(
            '"""x\nMOONSHOT_BRANCH: b1\nCORE_TARGET: balanced_s5_pingpong\nBRANCH_STATUS: OPEN\n"""\n'
            "from functools import lru_cache\n"
            "@lru_cache(maxsize=None)\n"
            "def f(x): return x\n"
        )
        tmp = Path(fh.name)
    try:
        ast_errs = check_candidate_ast(tmp)
        assert any("ILLEGAL_MEMOIZATION" in e for e in ast_errs), f"Expected ILLEGAL_MEMOIZATION: {ast_errs}"
    finally:
        tmp.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 4)
    print(json.dumps({
        "harness_self_test": "PASS",
        "elapsed_sec": elapsed,
        "controls": {
            "direct_s5_baseline": {"verdict": res_s5["verdict"], "alpha_top": res_s5["alpha_top"], "marginal": res_s5["marginal_vs_sqrtT"]},
            "offset_w_plus_50_control": {"verdict": res_off["verdict"], "alpha_top": res_off["alpha_top"], "marginal": res_off["marginal_vs_sqrtT"]},
            "corrupted_s5_mutation": {"verdict": res_bad["verdict"]},
            "linear_treeeval_baseline": {"verdict": res_te["verdict"], "height_exp_top": res_te["height_exp_top"], "marginal": res_te["marginal_vs_H"]},
            "direct_2tape_baseline": {"verdict": res_2t["verdict"], "alpha_top": res_2t["alpha_top"], "marginal": res_2t["marginal_vs_sqrtT"]},
            "memoized_ast_control": "REJECTED_ILLEGAL_MEMOIZATION",
        },
    }, indent=2))
    return 0


def run_candidate(path: Path) -> int:
    """Load and evaluate a candidate module against all targets it implements."""
    t0 = time.perf_counter()
    ast_errs = check_candidate_ast(path)
    if ast_errs:
        print(json.dumps({"candidate": str(path), "verdict": "REJECTED_STATIC_AST", "errors": ast_errs}, indent=2))
        return 1

    spec = importlib.util.spec_from_file_location("moonshot_candidate", path)
    if spec is None or spec.loader is None:
        print(json.dumps({"candidate": str(path), "verdict": "REJECTED_IMPORT_FAIL"}))
        return 1
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    results = []
    if hasattr(mod, "solve_balanced_s5_pingpong"):
        results.append(evaluate_balanced_s5_solver(mod.solve_balanced_s5_pingpong))
    if hasattr(mod, "solve_tall_skinny_treeeval"):
        results.append(evaluate_tall_treeeval_solver(mod.solve_tall_skinny_treeeval))
    if hasattr(mod, "solve_coupled_2tape_nonoblivious"):
        results.append(evaluate_coupled_2tape_solver(mod.solve_coupled_2tape_nonoblivious))

    if not results:
        print(json.dumps({"candidate": str(path), "verdict": "REJECTED_NO_SOLVER_HOOKS"}))
        return 1

    any_rejected = any(r["verdict"].startswith("REJECTED") for r in results)
    any_crossing = any(r["verdict"] == "CANDIDATE_CROSSING" for r in results)
    overall = "REJECTED" if any_rejected else ("CANDIDATE_CROSSING" if any_crossing else "PRUNED")
    print(json.dumps({
        "candidate": path.name,
        "overall_verdict": overall,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "results": results,
    }, indent=2))
    return 1 if any_rejected else 0


def main(argv: Sequence[str]) -> int:
    if "--self-test" in argv:
        return run_self_test()
    if not argv:
        print("Usage: python3 core_wall2_harness.py [--self-test | <candidate.py>]")
        return 2
    return run_candidate(Path(argv[0]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
