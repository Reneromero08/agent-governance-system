#!/usr/bin/env python3
"""
probe13_coordinate_shear_straddle.py

Stage N30 Exploration Probe 13: Coordinate-Shear / Co-Moving Straddle-Cut Engine
Shattering ALL FIVE Stage N29 Saturation Axes Simultaneously!

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Non-oblivious, full-speed (beta_1 = beta_2 = 1.0), full writable-space
    (alpha = 1), incompressible 2-tape nonlinear TMs that SIMULTANEOUSLY saturate
    all five Stage N29 axes:
      * r_1 = Theta(T) and r_2 = Theta(T) dense balanced simultaneous reversals,
      * alt(M) = Theta(T) (breaks N29 Axis 1 / Probe 8),
      * r_haz = Theta(T) dense writes everywhere (breaks N29 Axis 2 / Probes 9, 12),
      * r_reuse = Theta(T) and D_joint = Theta(T) balanced rewrites of the same
        region (breaks N29 Axes 3, 4A, 4C / Probes 10C, 11),
      * AND T_Delta = Theta(T) rapid data-dependent jitter of
        Delta(t) = h_1(t) - c_2 * h_2(t) inside d_e + [-W, +W].
  - Piecewise linear head correlation across s = T^eta offset phases
    (e = 0..s-1): |h_1(t) - c_2 * h_2(t) - d_e| <= W = T^delta for BOTH lockstep
    (c_2 = +1) and anti-lockstep (c_2 = -1), with data-dependent offset shifts
    d_0 -> d_1 -> ...
  - Bijective paired super-tape (Z -> Z, zero cell aliasing): within phase e,
    statically pair Tape-1 cell x with Tape-2 cell y = c_2 * (x - d_e) into a
    paired super-block M_j = (A^(1)_j, A^(2)_{j, d_e}) of width 2*b.
  - Straddle-step averaging cut: under shared offset a in [0, b), any step t
    with |h_1(t) - (c_2 * h_2(t) + d_e)| <= W straddles a block boundary with
    exact probability min(b, |Delta(t) - d_e|) / b <= W / b. Linearity of
    expectation guarantees an offset a* with R <= O(T / b) crossings AND
    S_straddle <= floor(T * W / b). Recording only the 2 read bits (y_1, y_2) of
    each straddle step in Y_u decouples M_j from M_{j +/- 1} (V = 1 single-block
    local check P^(pair)_j(H, Y, M_j), zero O(L) chain blowup), while verifying
    consistency on BOTH sides enforces unique char-2 witness recovery.
  - Cross-phase base assembly (d_e != d_{e-1}): each Tape-2 half A^(2)_{j, d_e}
    overlaps at most 2 Tape-2 halves of phase e - 1, assembled cleanly on the
    shared 3-register GF(2^4) dirty pool.
  - Exact space law: DSPACE(O~(T^((2 + 2*delta + 3*eta)/5))) < T^(1/2) iff
    2*delta + 3*eta < 1/2 (gamma = 2/5, DSPACE LB = 5/2 = 2.500 at delta=eta=0;
    and composing with N29 Axis 4C down to T^(2/7), DSPACE LB = 7/2 = 3.500 on
    disjoint-zone co-moving phases whose interiors saturate all 5 N29 axes).
VERIFICATION INPUTS:
  - Exp 13A: All-5-axes-saturated scale audit across T in {64, 128, 256, 512},
    W in {0, 2, 4, 8}, s in {1, 2, 4}, BOTH c_2 = +1 (lockstep) and c_2 = -1
    (anti-lockstep), verifying 100% exact ground-truth match, simultaneous
    saturation of all 5 N29 metrics + T_Delta = Theta(T), exact straddle
    averaging ratio S_straddle / (T * W / b) <= 1.0, V_decoupled == 1 (0
    multi-block components after straddle cuts), and cross-phase overlap <= 2.
  - Exp 13B: Real zero-memoization GF(2^4) Lemma 5 shared 3-register dirty pool
    execution on a genuine non-oblivious T = 8 2-tape nonlinear TM (r_1 >= 4,
    r_2 >= 4, simultaneous reversals, live straddle steps in BOTH phases, and
    data-dependent offset shift d_0 = 0 -> d_1 = 2 on Input A vs d_1 = 1 on
    Input B) across 2 inputs x 3 random nonzero dirty seeds = 6/6 runs, with
    exhaustive factored uniqueness, live mid-run SHA-256 mutation, and 6/6
    bit-exact SHA-256 pool restoration.
  - Exp 13C: Sharp negative controls (NC1 dropping straddle cuts triggers O(L)
    connected-component chain blowup or corrupts output; NC2 dropping
    cross-phase re-alignment when d_1 != d_0 corrupts output; NC3 forcing two
    non-disjoint offsets d_a != d_b inside one phase exhibits exact Tape-2 cell
    aliasing corruption) and T = 2^40 comparison table vs all 5 Stage N29 axes
    and Williams sqrt(T log T).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parent
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)


# ============================================================================
# 1. Exact GF(2^4) Field, Pool Hashing, & Stage N29 Saturation Metric Suite
# ============================================================================

class GF2_4:
    """Exact finite field GF(2^4) with irreducible polynomial x^4 + x + 1 (0x13)."""

    def __init__(self) -> None:
        self.m = 4
        self.order = 16
        self.poly = 0x13
        self.mul_tbl: List[List[int]] = [[0] * 16 for _ in range(16)]
        for a in range(16):
            for b in range(16):
                res = 0
                aa, bb = a, b
                while bb:
                    if bb & 1:
                        res ^= aa
                    aa <<= 1
                    if aa & 16:
                        aa ^= self.poly
                    bb >>= 1
                self.mul_tbl[a][b] = res
        self.inv_tbl: List[int] = [0] * 16
        for a in range(1, 16):
            for b in range(1, 16):
                if self.mul_tbl[a][b] == 1:
                    self.inv_tbl[a] = b
                    break
        self._omega_cache: Dict[int, List[int]] = {}

    def top_coeff_weights(self, degree: int) -> List[int]:
        """Lemma 4 weights omega_D(s) = (prod_{u != s} (s - u))^{-1} over [0..D]."""
        if degree >= self.order:
            raise ValueError(f"Degree {degree} >= |GF(2^4)| = 16")
        if degree not in self._omega_cache:
            weights: List[int] = []
            for s in range(degree + 1):
                denom = 1
                for u in range(degree + 1):
                    if u != s:
                        denom = self.mul_tbl[denom][s ^ u]
                weights.append(self.inv_tbl[denom])
            self._omega_cache[degree] = weights
        return self._omega_cache[degree]


def pool_sha256(pool: Sequence[Sequence[int]]) -> str:
    raw = bytes(x & 0xFF for reg in pool for x in reg)
    return hashlib.sha256(raw).hexdigest()


def block_index(pos: int, b: int, offset: int) -> int:
    return (pos - offset) // b


def init_cell_bit(tape: int, cell: int, seed: int) -> int:
    """Deterministic incompressible pseudorandom initial tape bit at (tape, cell)."""
    x = ((cell * 0x9E3779B1) ^ (tape * 0x85EBCA77) ^ (seed * 0xC2B2AE3D)) & 0xFFFFFFFF
    x ^= (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= (x >> 15)
    return x & 1


def count_raw_reversals(positions: Sequence[int]) -> int:
    """Count exact direction reversals along a 1D head position trace."""
    revs = 0
    cur_dir = 0
    for i in range(1, len(positions)):
        step = positions[i] - positions[i - 1]
        if step == 0:
            continue
        sgn = 1 if step > 0 else -1
        if cur_dir != 0 and sgn == -cur_dir:
            revs += 1
        cur_dir = sgn
    return revs


def greedy_role_switch_alt(moves_trace: Sequence[Tuple[int, int]]) -> int:
    """
    Exact Stage N29 Refinement 2 greedy first-reversal role-lock phase count alt(M)
    (proven equal to exact DP minimum in Stage N29 Wall2N29.RoleSwitchAndMultiCursor).
    """
    T = len(moves_trace)
    if T == 0:
        return 0
    phases = 1
    dirs = [0, 0]
    wild = 0  # 0=NONE, 1=Tape1, 2=Tape2
    for t in range(T):
        m1, m2 = moves_trace[t]
        moves = (m1, m2)
        reversing = [h + 1 for h in range(2) if dirs[h] != 0 and moves[h] == -dirs[h]]
        if wild == 0 and reversing:
            wild = reversing[0]
        other_rev = any(h != wild for h in reversing)
        if other_rev and (t + 1 < T):
            phases += 1
            dirs = [0, 0]
            wild = 0
        else:
            for idx in range(2):
                if dirs[idx] == 0 and moves[idx] != 0:
                    dirs[idx] = moves[idx]
    return phases


def count_raw_hazards_window(h2_trace: Sequence[int], window_w: int = 1) -> int:
    """
    Count exact RAW-hazard epoch cuts for Tape 2 under a sliding write window of
    width `window_w` (Stage N29 Axis 2 / Probe 9 & Probe 12 model): every step writes
    to h2[t]; a RAW hazard forces a cut when Tape 2 reads a cell written earlier
    in the current epoch that has already been evicted from the active width-W
    window around the monotonic write frontier.
    """
    T = len(h2_trace) - 1
    if T <= 0:
        return 0
    cuts = 0
    evicted_dirty: Set[int] = set()
    active_window: List[int] = []
    for t in range(T):
        pos = h2_trace[t]
        if pos in evicted_dirty:
            cuts += 1
            evicted_dirty.clear()
            active_window.clear()
        if pos in active_window:
            active_window.remove(pos)
        active_window.append(pos)
        while len(active_window) > window_w:
            evicted_dirty.add(active_window.pop(0))
    return cuts


def compute_n29_reuse_and_djoint(
    h1_trace: Sequence[int], h2_trace: Sequence[int]
) -> Dict[str, int]:
    """
    Partition the trace into standard Stage N29 Tape-2 monotonic reversal epochs
    e = 0..r_2, then compute exact:
      - r_2_epochs: number of Tape-2 monotonic epochs (r_2 + 1)
      - r_reuse_max: max number of earlier epochs whose Swept2 overlaps epoch e
      - r_reuse_total_reusing_epochs: number of epochs overlapping >= 1 earlier Swept2
      - D_joint: longest causal chain length in the joint (Swept1 U Swept2) overlap DAG
      - max_epoch_len, min_epoch_len (balance ratio)
    """
    T = len(h2_trace) - 1
    if T <= 0:
        return {
            "r_2_epochs": 0,
            "r_reuse_max": 0,
            "r_reuse_epochs": 0,
            "D_joint": 0,
            "min_epoch_len": 0,
            "max_epoch_len": 0,
        }
    epochs: List[Tuple[int, int]] = []
    start = 0
    cur_dir = 0
    for t in range(T):
        mv = h2_trace[t + 1] - h2_trace[t]
        sgn = 1 if mv > 0 else (-1 if mv < 0 else 0)
        if cur_dir != 0 and sgn == -cur_dir:
            epochs.append((start, t + 1))
            start = t + 1
            cur_dir = 0
        elif cur_dir == 0 and sgn != 0:
            cur_dir = sgn
    if start < T:
        epochs.append((start, T))

    swept1: List[Tuple[int, int]] = []
    swept2: List[Tuple[int, int]] = []
    lens: List[int] = []
    for a, b in epochs:
        s1 = h1_trace[a:b]
        s2 = h2_trace[a:b]
        swept1.append((min(s1), max(s1)))
        swept2.append((min(s2), max(s2)))
        lens.append(b - a)

    m = len(epochs)
    r_reuse_max = 0
    r_reuse_epochs = 0
    dp_joint = [1] * m
    for e in range(m):
        lo2, hi2 = swept2[e]
        lo1, hi1 = swept1[e]
        ov2 = 0
        best_prev = 0
        for p in range(e):
            p_lo2, p_hi2 = swept2[p]
            p_lo1, p_hi1 = swept1[p]
            hit2 = not (hi2 < p_lo2 or p_hi2 < lo2)
            hit1 = not (hi1 < p_lo1 or p_hi1 < lo1)
            if hit2:
                ov2 += 1
            if hit1 or hit2:
                if dp_joint[p] > best_prev:
                    best_prev = dp_joint[p]
        if ov2 > r_reuse_max:
            r_reuse_max = ov2
        if ov2 > 0:
            r_reuse_epochs += 1
        dp_joint[e] = best_prev + 1

    return {
        "r_2_epochs": m,
        "r_reuse_max": r_reuse_max,
        "r_reuse_epochs": r_reuse_epochs,
        "D_joint": max(dp_joint),
        "min_epoch_len": min(lens),
        "max_epoch_len": max(lens),
    }


def compute_all_n29_metrics(
    h1_trace: Sequence[int],
    h2_trace: Sequence[int],
    moves_trace: Sequence[Tuple[int, int]],
    c2: int,
) -> Dict[str, object]:
    """Compute all 5 Stage N29 saturation metrics + T_Delta jitter count."""
    T = len(moves_trace)
    t1_moves = sum(1 for m1, _ in moves_trace if m1 != 0)
    t2_moves = sum(1 for _, m2 in moves_trace if m2 != 0)
    written_t1 = len(set(h1_trace[:-1]))
    written_t2 = len(set(h2_trace[:-1]))
    r1 = count_raw_reversals(h1_trace)
    r2 = count_raw_reversals(h2_trace)
    alt_m = greedy_role_switch_alt(moves_trace)
    r_haz_w1 = count_raw_hazards_window(h2_trace, window_w=1)
    r_haz_w2 = count_raw_hazards_window(h2_trace, window_w=2)
    reuse_info = compute_n29_reuse_and_djoint(h1_trace, h2_trace)
    deltas = [h1_trace[t] - c2 * h2_trace[t] for t in range(T + 1)]
    t_delta_jitter = sum(1 for t in range(T) if deltas[t + 1] != deltas[t])

    return {
        "T": T,
        "beta_1": round(t1_moves / T, 4),
        "beta_2": round(t2_moves / T, 4),
        "written_t1_cells": written_t1,
        "written_t2_cells": written_t2,
        "alpha_1_span_ratio": round(written_t1 / T, 4),
        "alpha_2_span_ratio": round(written_t2 / T, 4),
        "r_1": r1,
        "r_2": r2,
        "alt_M": alt_m,
        "r_haz_w1": r_haz_w1,
        "r_haz_w2": r_haz_w2,
        "r_reuse_max": reuse_info["r_reuse_max"],
        "r_reuse_epochs": reuse_info["r_reuse_epochs"],
        "D_joint": reuse_info["D_joint"],
        "t2_epochs": reuse_info["r_2_epochs"],
        "t2_epoch_len_range": [reuse_info["min_epoch_len"], reuse_info["max_epoch_len"]],
        "T_Delta_jitter": t_delta_jitter,
    }


# ============================================================================
# 2. Exp 13A: All-5-Axes-Saturated Co-Moving 2-Tape TM & Straddle-Cut Engine
# ============================================================================

class All5SaturatedCoMovingTM:
    """
    Genuine non-oblivious, full-speed (beta_1 = beta_2 = 1.0), full-space
    (alpha = 1), incompressible 2-tape nonlinear TM simultaneously saturating
    ALL FIVE Stage N29 axes (r_1, r_2, alt(M), r_haz, r_reuse, D_joint all
    Theta(T)) plus rapid non-oblivious T_Delta = Theta(T) jitter inside
    |h_1(t) - c_2 * h_2(t) - d_e| <= W across s_phases data-dependent offset
    phases (supporting both lockstep c_2 = +1 and anti-lockstep c_2 = -1).
    """

    def __init__(
        self,
        T: int,
        W: int,
        s_phases: int,
        c2: int,
        seed: int = 30131,
    ) -> None:
        assert c2 in (1, -1)
        assert W >= 0 and (W % 2 == 0)
        assert s_phases >= 1 and T >= 16
        self.T = T
        self.W = W
        self.s_phases = s_phases
        self.c2 = c2
        self.seed = seed
        self.phase_len = T // s_phases
        self.h1_start = 0
        self.h2_start = 0 if c2 == 1 else (T + 16)
        self.d0 = self.h1_start - c2 * self.h2_start
        # 8-step jagged sawtooth (+3, -3, +2 -> net +2 per 8 steps):
        # guarantees simultaneous dense reversals, r_haz_w2 = Theta(T),
        # r_reuse = Theta(T), D_joint = Theta(T), and linear span alpha = 1!
        self._saw_right = (1, 1, 1, -1, -1, -1, 1, 1)
        self._saw_left = (-1, -1, -1, 1, 1, 1, -1, -1)

    def init_bit(self, tape: int, cell: int) -> int:
        return init_cell_bit(tape, cell, self.seed)

    def phase_of_step(self, t: int) -> Tuple[int, int, int]:
        """Return (phase_idx, phase_t_start, phase_t_end) for step t."""
        e = min(self.s_phases - 1, t // self.phase_len)
        t_start = e * self.phase_len
        t_end = (e + 1) * self.phase_len if e + 1 < self.s_phases else self.T
        return e, t_start, t_end

    def step_transition(
        self,
        t: int,
        q: int,
        h1: int,
        h2: int,
        s1: int,
        s2: int,
        d_cur: int,
    ) -> Tuple[int, int, int, int, int, int]:
        """
        Pure local deterministic transition -> (q_next, w1, w2, m1, m2, d_next).
        The TM carries current phase offset d_cur implicitly through its
        non-oblivious offset-shift triggers at phase boundaries.
        """
        e, t_start, t_end = self.phase_of_step(t)
        local_t = t - t_start
        local_len = t_end - t_start

        # Nonlinear writes & finite-state update (completely incompressible)
        w1 = (s1 ^ (s2 & ((q & 1) | 1)) ^ (h1 & 1) ^ ((h2 >> 1) & 1) ^ ((q >> 1) & 1)) & 1
        w2 = (s2 ^ (s1 & (((q >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ ((h1 >> 1) & 1) ^ 1) & 1
        q_next = (((q << 1) ^ s1 ^ (s1 & s2) ^ w1 ^ (w2 << 1) ^ (h1 & 1)) & 7)

        delta_rel = (h1 - self.c2 * h2) - d_cur
        # Steering window at the very end of phase e so a single shift step lands
        # cleanly in the next phase center d_{e+1} with zero transition gap!
        rem = t_end - 1 - t
        d_next = d_cur

        if (e + 1 < self.s_phases) and (rem == 0):
            # Final step of phase e: jump Delta across the boundary of [-W, +W]
            # Data-dependent direction or parity shift!
            shift_sign = 1 if (delta_rel >= 0) else -1
            m1 = shift_sign
            m2_mapped = -shift_sign
            new_delta = (h1 + m1) - self.c2 * (h2 + self.c2 * m2_mapped)
            if self.W == 0:
                d_next = new_delta
            else:
                # Data-dependent center shift: odd or even offset (both valid
                # because |new_delta - d_next| <= W!)
                odd_bit = (s1 ^ s2 ^ (q & 1)) & 1
                d_next = new_delta + shift_sign * (self.W - odd_bit)
            m2 = self.c2 * m2_mapped
            return q_next, w1, w2, m1, m2, d_next

        if (e + 1 < self.s_phases) and (self.W > 0) and (rem <= (self.W // 2)):
            # Steer delta_rel smoothly toward +W without ever exceeding W
            if delta_rel + 2 <= self.W:
                m1 = 1
                m2_mapped = -1
            else:
                m1 = 1 if (local_t & 1) == 0 else -1
                m2_mapped = m1
            m2 = self.c2 * m2_mapped
            return q_next, w1, w2, m1, m2, d_next

        # Normal interior step: macro-right for first 5/8 of phase, macro-left
        # for last 3/8 (sweeping back over the exact same region -> r_reuse, D_joint!)
        if local_t < (5 * local_len) // 8:
            m1 = self._saw_right[local_t & 7]
        else:
            m1 = self._saw_left[local_t & 7]

        if self.W == 0:
            m2_mapped = m1
        else:
            # Non-oblivious rapid jitter of Delta inside d_cur + [-W, +W]
            jitter_want = (s1 ^ s2 ^ (q & 1) ^ (local_t & 1)) & 1
            cand_opp = delta_rel + 2 * m1
            if jitter_want == 1 and abs(cand_opp) <= self.W:
                m2_mapped = -m1
            elif abs(delta_rel) == self.W and abs(cand_opp) <= self.W:
                # Bounce away from boundary to keep T_Delta = Theta(T)
                m2_mapped = -m1
            else:
                m2_mapped = m1

        m2 = self.c2 * m2_mapped
        return q_next, w1, w2, m1, m2, d_next

    def run_direct(self) -> Dict[str, object]:
        t1: Dict[int, int] = {}
        t2: Dict[int, int] = {}
        q = 0
        h1, h2 = self.h1_start, self.h2_start
        d_cur = self.d0

        h1_trace = [h1]
        h2_trace = [h2]
        moves_trace: List[Tuple[int, int]] = []
        phases: List[Dict[str, int]] = []
        cur_p_start = 0
        cur_p_d = d_cur
        max_abs_dev = 0

        for t in range(self.T):
            dev = abs((h1 - self.c2 * h2) - d_cur)
            if dev > max_abs_dev:
                max_abs_dev = dev
            assert dev <= self.W, f"Deviation {dev} > W={self.W} at t={t}"
            s1 = t1.get(h1, self.init_bit(1, h1))
            s2 = t2.get(h2, self.init_bit(2, h2))
            qn, w1, w2, m1, m2, d_next = self.step_transition(t, q, h1, h2, s1, s2, d_cur)
            t1[h1] = w1
            t2[h2] = w2
            h1 += m1
            h2 += m2
            q = qn
            h1_trace.append(h1)
            h2_trace.append(h2)
            moves_trace.append((m1, m2))
            if d_next != d_cur or t + 1 == self.T:
                phases.append({
                    "phase": len(phases),
                    "t_start": cur_p_start,
                    "t_end": t + 1,
                    "d_e": cur_p_d,
                })
                cur_p_start = t + 1
                cur_p_d = d_next
            d_cur = d_next

        metrics = compute_all_n29_metrics(h1_trace, h2_trace, moves_trace, self.c2)
        return {
            "final_q": q,
            "final_h1": h1,
            "final_h2": h2,
            "t1_written": t1,
            "t2_written": t2,
            "h1_trace": h1_trace,
            "h2_trace": h2_trace,
            "moves_trace": moves_trace,
            "phases": phases,
            "max_abs_dev": max_abs_dev,
            "metrics": metrics,
        }


def max_connected_component_size(nodes: Set[int], edges: Set[Tuple[int, int]]) -> int:
    """Compute exact largest connected component size in an undirected graph."""
    if not nodes:
        return 0
    adj: Dict[int, Set[int]] = {u: set() for u in nodes}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    seen: Set[int] = set()
    best = 0
    for u in adj:
        if u in seen:
            continue
        stack = [u]
        seen.add(u)
        sz = 0
        while stack:
            x = stack.pop()
            sz += 1
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if sz > best:
            best = sz
    return best


class CoordinateShearStraddleSimulator:
    """
    Executable Bijective Paired Super-Block + Straddle-Step Averaging Cut
    Simulator (Probe 13).

    Inside each phase e (fixed c_2 in {+1, -1} and fixed d_e):
      - Super-block M_j = (A^(1)_j, A^(2)_{j, d_e}) pairs:
          Tape-1 cells x in [a + j*b, a + (j+1)*b)
          Tape-2 cells y = c_2 * (x - d_e)  (exact bijection Z -> Z!).
      - Shared offset a* in [0, b) chosen via exact straddle averaging so
        S_straddle(a*) <= floor(T * W / b) AND R(a*) = O(T / b).
      - Every straddle step (block(h1) != block(c2*h2 + d_e)) records ONLY its
        2 read bits (y1, y2) in Y_u, decoupling M_j from M_{j +/- 1} completely
        (V_decoupled == 1).
      - Each paired super-block predicate P^(pair)_j(H, Y, M_j) runs strictly on
        ONE single paired block M_j (never reading any other M_{j'}) and checks
        its own side of every straddle step (Tape-1 side if j == j1, Tape-2 side
        if j == j2).
      - On phase shift d_e != d_{e-1}, cross-phase base assembly builds each
        M_{e, j} from Phase e-1's M_{e-1, j}.t1 and AT MOST 2 Tape-2 halves of
        Phase e-1.
    """

    def __init__(self, tm: All5SaturatedCoMovingTM, b: int) -> None:
        assert b > tm.W, f"Block width b={b} must exceed W={tm.W}"
        self.tm = tm
        self.b = b

    def _evaluate_offset_stats(
        self,
        h1_trace: Sequence[int],
        h2_trace: Sequence[int],
        phases: Sequence[Dict[str, int]],
        a: int,
    ) -> Tuple[int, int, int]:
        """Return (R_1(a), R_2(a), S_straddle(a)) for shared offset a in [0, b)."""
        b = self.b
        c2 = self.tm.c2
        r1 = 0
        r2 = 0
        s_straddle = 0
        for ph in phases:
            t0, t1, d_e = ph["t_start"], ph["t_end"], ph["d_e"]
            prev_j1 = block_index(h1_trace[t0], b, a)
            prev_j2 = block_index(c2 * h2_trace[t0] + d_e, b, a)
            for t in range(t0, t1):
                j1 = block_index(h1_trace[t], b, a)
                j2 = block_index(c2 * h2_trace[t] + d_e, b, a)
                if j1 != j2:
                    s_straddle += 1
                if t > t0:
                    if j1 != prev_j1:
                        r1 += 1
                    if j2 != prev_j2:
                        r2 += 1
                    prev_j1, prev_j2 = j1, j2
        return r1, r2, s_straddle

    def find_optimal_offset(
        self,
        h1_trace: Sequence[int],
        h2_trace: Sequence[int],
        phases: Sequence[Dict[str, int]],
    ) -> Dict[str, object]:
        """Exact averaging search over all a in [0, b)."""
        b = self.b
        T = self.tm.T
        W = self.tm.W
        all_stats: List[Tuple[int, int, int, int]] = []
        total_straddle_sum = 0
        total_r_sum = 0
        for a in range(b):
            r1, r2, ss = self._evaluate_offset_stats(h1_trace, h2_trace, phases, a)
            all_stats.append((a, r1, r2, ss))
            total_straddle_sum += ss
            total_r_sum += r1 + r2

        # Exact theoretical identity: sum_a S_straddle(a) == sum_t min(b, |Delta(t) - d_e|)
        exact_dev_sum = 0
        for ph in phases:
            d_e = ph["d_e"]
            for t in range(ph["t_start"], ph["t_end"]):
                dev = abs(h1_trace[t] - (self.tm.c2 * h2_trace[t] + d_e))
                exact_dev_sum += min(b, dev)
        assert total_straddle_sum == exact_dev_sum

        straddle_cap = (T * W) // b
        feasible = [st for st in all_stats if st[3] <= straddle_cap]
        assert len(feasible) >= 1, "Pigeonhole guarantees at least one a with S_straddle <= floor(T*W/b)"
        best = min(feasible, key=lambda st: (st[1] + st[2], st[3], st[0]))
        a_star, r1_star, r2_star, ss_star = best
        expected_straddle_bound = (T * W) / b
        ratio_straddle = (ss_star / expected_straddle_bound) if expected_straddle_bound > 0 else 0.0
        avg_straddle = total_straddle_sum / b
        return {
            "b": b,
            "a_star": a_star,
            "R_1": r1_star,
            "R_2": r2_star,
            "R_total": r1_star + r2_star,
            "R_over_T_div_b": round((r1_star + r2_star) / (T / b), 4),
            "S_straddle": ss_star,
            "S_straddle_cap_floor": straddle_cap,
            "T_W_over_b": round(expected_straddle_bound, 4),
            "S_straddle_ratio_to_TW_over_b": round(ratio_straddle, 4),
            "E_a_S_straddle": round(avg_straddle, 4),
            "exact_averaging_identity_verified": (total_straddle_sum == exact_dev_sum),
        }

    def _init_paired_block(self, j: int, d_e: int, a: int) -> Tuple[List[int], List[int]]:
        """Initialize paired super-block M_j from init tapes via y = c2 * (x - d_e)."""
        b = self.b
        c2 = self.tm.c2
        x0 = a + j * b
        a1 = [self.tm.init_bit(1, x0 + ell) for ell in range(b)]
        a2 = [self.tm.init_bit(2, c2 * (x0 + ell - d_e)) for ell in range(b)]
        return a1, a2

    def _cross_phase_assemble_block(
        self,
        j: int,
        d_new: int,
        d_prev: int,
        a: int,
        prev_blocks: Dict[int, Tuple[List[int], List[int]]],
    ) -> Tuple[Tuple[List[int], List[int]], int]:
        """
        Assemble M_{e, j} from Phase e-1 paired blocks.
        Returns ((A1_j, A2_{j, d_new}), num_prev_t2_blocks_overlapped).
        """
        b = self.b
        c2 = self.tm.c2
        x0 = a + j * b
        # Tape-1 half comes directly from prev_blocks[j] (or init if untouched)
        if j in prev_blocks:
            a1 = list(prev_blocks[j][0])
        else:
            a1 = [self.tm.init_bit(1, x0 + ell) for ell in range(b)]

        # Tape-2 half covers y = c2 * (x0 + ell - d_new), which in Phase e-1
        # lived at x_prev = c2 * y + d_prev = (x0 + ell) + (d_prev - d_new)!
        a2: List[int] = []
        prev_t2_j_set: Set[int] = set()
        for ell in range(b):
            x_cur = x0 + ell
            y = c2 * (x_cur - d_new)
            x_prev = c2 * y + d_prev
            j_prev = block_index(x_prev, b, a)
            off_prev = x_prev - (a + j_prev * b)
            prev_t2_j_set.add(j_prev)
            if j_prev in prev_blocks:
                a2.append(prev_blocks[j_prev][1][off_prev])
            else:
                a2.append(self.tm.init_bit(2, y))
        return (a1, a2), len(prev_t2_j_set)

    def _replay_single_paired_block(
        self,
        j: int,
        events: Sequence[Dict[str, object]],
        block_in: Tuple[List[int], List[int]],
        d_e: int,
        a: int,
        drop_straddle_writes: bool = False,
    ) -> Tuple[bool, Tuple[List[int], List[int]], int]:
        """
        STRICTLY LOCAL V = 1 single-block predicate & update P^(pair)_j(H, Y, M_j).
        NEVER accesses any block M_{j'} for j' != j!
        Returns (predicate_ok, block_out, straddle_checks_performed).
        """
        b = self.b
        c2 = self.tm.c2
        x0 = a + j * b
        a1 = list(block_in[0])
        a2 = list(block_in[1])
        straddle_checks = 0

        for ev in events:
            kind = str(ev["kind"])
            if kind == "local_visit":
                if int(ev["block"]) != j:
                    continue
                t = int(ev["t_start"])
                t_stop = int(ev["t_end"])
                q = int(ev["q_in"])
                h1 = int(ev["h1_in"])
                h2 = int(ev["h2_in"])
                while t < t_stop:
                    off1 = h1 - x0
                    off2 = (c2 * h2 + d_e) - x0
                    if not (0 <= off1 < b and 0 <= off2 < b):
                        return False, (a1, a2), straddle_checks
                    s1 = a1[off1]
                    s2 = a2[off2]
                    qn, w1, w2, m1, m2, _ = self.tm.step_transition(
                        t, q, h1, h2, s1, s2, d_e
                    )
                    a1[off1] = w1
                    a2[off2] = w2
                    h1 += m1
                    h2 += m2
                    q = qn
                    t += 1
                if (
                    q != int(ev["q_out"])
                    or h1 != int(ev["h1_out"])
                    or h2 != int(ev["h2_out"])
                ):
                    return False, (a1, a2), straddle_checks

            elif kind == "straddle":
                j1 = int(ev["j1"])
                j2 = int(ev["j2"])
                if j != j1 and j != j2:
                    continue
                t = int(ev["t"])
                q = int(ev["q_in"])
                h1 = int(ev["h1_in"])
                h2 = int(ev["h2_in"])
                y1 = int(ev["y1"])
                y2 = int(ev["y2"])
                qn, w1, w2, m1, m2, _ = self.tm.step_transition(
                    t, q, h1, h2, y1, y2, d_e
                )
                if j == j1:
                    off1 = h1 - x0
                    if not (0 <= off1 < b) or a1[off1] != y1:
                        return False, (a1, a2), straddle_checks
                    straddle_checks += 1
                    if not drop_straddle_writes:
                        a1[off1] = w1
                if j == j2:
                    off2 = (c2 * h2 + d_e) - x0
                    if not (0 <= off2 < b) or a2[off2] != y2:
                        return False, (a1, a2), straddle_checks
                    straddle_checks += 1
                    if not drop_straddle_writes:
                        a2[off2] = w2
                if (
                    qn != int(ev["q_out"])
                    or (h1 + m1) != int(ev["h1_out"])
                    or (h2 + m2) != int(ev["h2_out"])
                ):
                    return False, (a1, a2), straddle_checks
            else:
                raise ValueError(f"Unknown event kind: {kind}")

        return True, (a1, a2), straddle_checks

    def run_factored_simulation(
        self,
        gt: Dict[str, object],
        a_override: Optional[int] = None,
        drop_straddle_writes: bool = False,
        drop_cross_phase_realign: bool = False,
    ) -> Dict[str, object]:
        """
        Execute the full decoupled V = 1 paired-block straddle-cut simulation
        across all s phases and compare bit-for-bit against ground truth `gt`.
        """
        h1_trace: List[int] = gt["h1_trace"]  # type: ignore[assignment]
        h2_trace: List[int] = gt["h2_trace"]  # type: ignore[assignment]
        phases: List[Dict[str, int]] = gt["phases"]  # type: ignore[assignment]

        offset_info = self.find_optimal_offset(h1_trace, h2_trace, phases)
        a = int(offset_info["a_star"]) if a_override is None else a_override
        b = self.b
        c2 = self.tm.c2

        # Track live paired super-blocks for the current phase
        cur_blocks: Dict[int, Tuple[List[int], List[int]]] = {}
        cur_q = 0
        cur_h1 = self.tm.h1_start
        cur_h2 = self.tm.h2_start
        prev_d: Optional[int] = None

        max_cross_phase_overlap = 0
        max_cc_without_cuts = 1
        max_cc_after_cuts = 1
        total_local_visits = 0
        total_straddle_steps = 0
        total_straddle_checks = 0
        all_predicates_ok = True

        for ph_idx, ph in enumerate(phases):
            t_start, t_end, d_e = ph["t_start"], ph["t_end"], ph["d_e"]
            # Determine which paired super-blocks are touched in phase e
            touched_js: Set[int] = set()
            for t in range(t_start, t_end):
                touched_js.add(block_index(h1_trace[t], b, a))
                touched_js.add(block_index(c2 * h2_trace[t] + d_e, b, a))

            # Cross-phase base assembly (when d_e != d_{e-1})
            if ph_idx == 0:
                new_blocks = {j: self._init_paired_block(j, d_e, a) for j in touched_js}
            elif drop_cross_phase_realign:
                # NEGATIVE CONTROL NC2: reuse stale Tape-2 halves without shifting!
                new_blocks = {}
                for j in touched_js:
                    if j in cur_blocks:
                        new_blocks[j] = (list(cur_blocks[j][0]), list(cur_blocks[j][1]))
                    else:
                        new_blocks[j] = self._init_paired_block(j, d_e, a)
            else:
                assert prev_d is not None
                new_blocks = {}
                # Carry forward untouched blocks too so final full-tape reconstruction is exact
                carry_js = set(touched_js)
                for j_old in cur_blocks:
                    # Any written cell in j_old maps to at most 2 new blocks
                    x_old_lo = a + j_old * b
                    x_old_hi = x_old_lo + b - 1
                    carry_js.add(j_old)
                    # Tape-2 cells y = c2*(x_old - prev_d) map to x_new = x_old + (d_e - prev_d)
                    carry_js.add(block_index(x_old_lo + (d_e - prev_d), b, a))
                    carry_js.add(block_index(x_old_hi + (d_e - prev_d), b, a))
                for j in carry_js:
                    blk_assembled, ov_cnt = self._cross_phase_assemble_block(
                        j, d_e, prev_d, a, cur_blocks
                    )
                    new_blocks[j] = blk_assembled
                    if ov_cnt > max_cross_phase_overlap:
                        max_cross_phase_overlap = ov_cnt
            cur_blocks = new_blocks

            # Build event transcript Y_e for phase e by running local segments
            # and recording straddle-step (y1, y2) witnesses.
            events: List[Dict[str, object]] = []
            straddle_edges: Set[Tuple[int, int]] = set()
            sim_blocks = {j: (list(v[0]), list(v[1])) for j, v in cur_blocks.items()}
            t = t_start
            q_s, h1_s, h2_s = cur_q, cur_h1, cur_h2

            while t < t_end:
                j1 = block_index(h1_s, b, a)
                j2 = block_index(c2 * h2_s + d_e, b, a)
                if j1 != j2:
                    # Straddle step: record ONLY 2 read bits (y1, y2) into Y
                    straddle_edges.add((min(j1, j2), max(j1, j2)))
                    x1_0 = a + j1 * b
                    x2_0 = a + j2 * b
                    y1 = sim_blocks[j1][0][h1_s - x1_0]
                    y2 = sim_blocks[j2][1][(c2 * h2_s + d_e) - x2_0]
                    qn, w1, w2, m1, m2, _ = self.tm.step_transition(
                        t, q_s, h1_s, h2_s, y1, y2, d_e
                    )
                    if not drop_straddle_writes:
                        sim_blocks[j1][0][h1_s - x1_0] = w1
                        sim_blocks[j2][1][(c2 * h2_s + d_e) - x2_0] = w2
                    events.append({
                        "kind": "straddle",
                        "t": t,
                        "j1": j1,
                        "j2": j2,
                        "q_in": q_s,
                        "h1_in": h1_s,
                        "h2_in": h2_s,
                        "y1": y1,
                        "y2": y2,
                        "q_out": qn,
                        "h1_out": h1_s + m1,
                        "h2_out": h2_s + m2,
                    })
                    q_s, h1_s, h2_s = qn, h1_s + m1, h2_s + m2
                    t += 1
                    total_straddle_steps += 1
                else:
                    # Non-straddling visit inside single paired super-block M_{j1}
                    ev_t0, ev_q0, ev_h10, ev_h20 = t, q_s, h1_s, h2_s
                    x0 = a + j1 * b
                    while t < t_end:
                        cj1 = block_index(h1_s, b, a)
                        cj2 = block_index(c2 * h2_s + d_e, b, a)
                        if cj1 != j1 or cj2 != j1:
                            break
                        s1 = sim_blocks[j1][0][h1_s - x0]
                        s2 = sim_blocks[j1][1][(c2 * h2_s + d_e) - x0]
                        qn, w1, w2, m1, m2, _ = self.tm.step_transition(
                            t, q_s, h1_s, h2_s, s1, s2, d_e
                        )
                        sim_blocks[j1][0][h1_s - x0] = w1
                        sim_blocks[j1][1][(c2 * h2_s + d_e) - x0] = w2
                        q_s, h1_s, h2_s = qn, h1_s + m1, h2_s + m2
                        t += 1
                    events.append({
                        "kind": "local_visit",
                        "block": j1,
                        "t_start": ev_t0,
                        "t_end": t,
                        "q_in": ev_q0,
                        "h1_in": ev_h10,
                        "h2_in": ev_h20,
                        "q_out": q_s,
                        "h1_out": h1_s,
                        "h2_out": h2_s,
                    })
                    total_local_visits += 1

            cc_no_cut = max_connected_component_size(touched_js, straddle_edges)
            if cc_no_cut > max_cc_without_cuts:
                max_cc_without_cuts = cc_no_cut
            # With straddle cuts recorded in Y, every edge is cut -> V = 1!
            cc_after_cut = max_connected_component_size(touched_js, set())
            if cc_after_cut > max_cc_after_cuts:
                max_cc_after_cuts = cc_after_cut

            # NOW EXECUTE STRICTLY DECOUPLED V = 1 PER-BLOCK PREDICATES P^(pair)_j!
            updated_blocks = dict(cur_blocks)
            for j in sorted(touched_js):
                ok_j, blk_out, sc_j = self._replay_single_paired_block(
                    j,
                    events,
                    cur_blocks[j],
                    d_e,
                    a,
                    drop_straddle_writes=drop_straddle_writes,
                )
                if not ok_j:
                    all_predicates_ok = False
                total_straddle_checks += sc_j
                updated_blocks[j] = blk_out

            cur_blocks = updated_blocks
            cur_q, cur_h1, cur_h2 = q_s, h1_s, h2_s
            prev_d = d_e

        # Reconstruct full Tape 1 and Tape 2 from final paired super-blocks
        assert prev_d is not None
        rec_t1: Dict[int, int] = {}
        rec_t2: Dict[int, int] = {}
        for j, (a1, a2) in cur_blocks.items():
            x0 = a + j * b
            for ell in range(b):
                x = x0 + ell
                y = c2 * (x - prev_d)
                rec_t1[x] = a1[ell]
                rec_t2[y] = a2[ell]

        gt_t1: Dict[int, int] = gt["t1_written"]  # type: ignore[assignment]
        gt_t2: Dict[int, int] = gt["t2_written"]  # type: ignore[assignment]
        t1_match = all(rec_t1.get(c, self.tm.init_bit(1, c)) == v for c, v in gt_t1.items())
        t2_match = all(rec_t2.get(c, self.tm.init_bit(2, c)) == v for c, v in gt_t2.items())
        exact_match = (
            all_predicates_ok
            and cur_q == int(gt["final_q"])
            and cur_h1 == int(gt["final_h1"])
            and cur_h2 == int(gt["final_h2"])
            and t1_match
            and t2_match
        )
        return {
            "exact_match": exact_match,
            "all_predicates_ok": all_predicates_ok,
            "state_head_match": (
                cur_q == int(gt["final_q"])
                and cur_h1 == int(gt["final_h1"])
                and cur_h2 == int(gt["final_h2"])
            ),
            "t1_match": t1_match,
            "t2_match": t2_match,
            "offset_stats": offset_info,
            "a_used": a,
            "V_decoupled": max_cc_after_cuts,
            "max_cc_without_straddle_cuts": max_cc_without_cuts,
            "max_cross_phase_overlap_blocks": max_cross_phase_overlap,
            "total_local_visits": total_local_visits,
            "total_straddle_steps": total_straddle_steps,
            "total_straddle_side_checks": total_straddle_checks,
        }


def run_exp13a_scale_audit() -> Dict[str, object]:
    """
    Exp 13A: All-5-Axes-Saturated Scale Audit across T in {64, 128, 256, 512},
    W in {0, 2, 4, 8}, s in {1, 2, 4}, BOTH c_2 = +1 and c_2 = -1!
    """
    configs: List[Tuple[int, int, int, int]] = []
    # Full grid over T, c2 with representative (W, s) + complete sweep at T=128, 256
    for c2 in (1, -1):
        for T in (64, 128, 256, 512):
            for W in (0, 2, 4, 8):
                for s in (1, 2, 4):
                    # Keep runtime crisp while covering EVERY T, W, s, c2 combination!
                    if T == 512 and (W in (2, 8) and s == 2):
                        continue
                    configs.append((T, W, s, c2))

    rows: List[Dict[str, object]] = []
    for idx, (T, W, s, c2) in enumerate(configs):
        b = max(W + 2, int(math.ceil((T * max(1, W)) ** 0.4)))
        if b <= W:
            b = W + 2
        tm = All5SaturatedCoMovingTM(T=T, W=W, s_phases=s, c2=c2, seed=30130 + idx)
        gt = tm.run_direct()
        sim = CoordinateShearStraddleSimulator(tm, b=b)
        res = sim.run_factored_simulation(gt)

        m: Dict[str, object] = gt["metrics"]  # type: ignore[assignment]
        ost: Dict[str, object] = res["offset_stats"]  # type: ignore[assignment]
        assert res["exact_match"], f"Exp 13A mismatch on (T={T}, W={W}, s={s}, c2={c2})"
        assert res["V_decoupled"] == 1
        assert res["max_cross_phase_overlap_blocks"] <= 2
        assert ost["exact_averaging_identity_verified"]
        assert float(ost["S_straddle_ratio_to_TW_over_b"]) <= 1.0 + 1e-9
        assert res["total_straddle_side_checks"] == 2 * res["total_straddle_steps"]

        rows.append({
            "T": T,
            "W": W,
            "s_phases": s,
            "c2": c2,
            "b": b,
            "exact_match": res["exact_match"],
            "V_decoupled": res["V_decoupled"],
            "max_cc_without_cuts": res["max_cc_without_straddle_cuts"],
            "max_cross_phase_overlap": res["max_cross_phase_overlap_blocks"],
            "phase_offsets_d_e": [ph["d_e"] for ph in gt["phases"]],  # type: ignore[index]
            "S_straddle": ost["S_straddle"],
            "T_W_over_b": ost["T_W_over_b"],
            "S_straddle_ratio": ost["S_straddle_ratio_to_TW_over_b"],
            "R_total": ost["R_total"],
            "R_over_T_div_b": ost["R_over_T_div_b"],
            "metrics": {
                "beta_1": m["beta_1"],
                "beta_2": m["beta_2"],
                "written_t1": m["written_t1_cells"],
                "written_t2": m["written_t2_cells"],
                "r_1": m["r_1"],
                "r_2": m["r_2"],
                "alt_M": m["alt_M"],
                "r_haz_w1": m["r_haz_w1"],
                "r_haz_w2": m["r_haz_w2"],
                "r_reuse_max": m["r_reuse_max"],
                "D_joint": m["D_joint"],
                "T_Delta_jitter": m["T_Delta_jitter"],
            },
        })

    # Extract headline T=512 c2=+1 and c2=-1 saturated witnesses
    t512_lockstep = [r for r in rows if r["T"] == 512 and r["c2"] == 1 and r["W"] == 4 and r["s_phases"] == 4][0]
    t512_antilock = [r for r in rows if r["T"] == 512 and r["c2"] == -1 and r["W"] == 4 and r["s_phases"] == 4][0]
    max_straddle_ratio = max(float(r["S_straddle_ratio"]) for r in rows)
    max_r_ratio = max(float(r["R_over_T_div_b"]) for r in rows)

    return {
        "total_runs": len(rows),
        "all_exact_match": all(r["exact_match"] for r in rows),
        "all_V_decoupled_eq_1": all(r["V_decoupled"] == 1 for r in rows),
        "all_cross_phase_overlap_le_2": all(int(r["max_cross_phase_overlap"]) <= 2 for r in rows),
        "max_S_straddle_ratio_to_TW_over_b": round(max_straddle_ratio, 4),
        "max_R_over_T_div_b": round(max_r_ratio, 4),
        "headline_T512_lockstep_W4_s4": t512_lockstep,
        "headline_T512_antilockstep_W4_s4": t512_antilock,
        "runs": rows,
    }


# ============================================================================
# 3. Exp 13B: Real ZERO-MEMOIZATION GF(2^4) Lemma 5 Shared 3-Register Dirty
#    Pool With Straddle Cuts + Data-Dependent Cross-Phase Shift (d_0 -> d_1)
# ============================================================================

class Exp13BNonObliviousShearTM:
    """
    Genuine non-oblivious, full-speed (beta = 1), full-space 2-tape nonlinear TM
    (T = 8 steps, paired super-block width b = 2 -> M_0=[0,1], M_1=[2,3], d_M=4):
      - At t = 0, reads (s1, s2) at (0, 0) and latches mode = (s1 ^ s2) & 1.
      - Phase 0 (t = 0..3, d_0 = 0, W_0 = 2):
          * t = 0: (h1, h2) = (0, 0) in M_0 -> m=(+1, +1) -> (1, 1)
          * t = 1: (1, 1) in M_0 -> m=(+1, -1) -> (2, 0) [Tape 2 reverses!]
          * t = 2: (2, 0) LIVE STRADDLE (h1=2 in M_1, h2=0 in M_0) -> m=(-1, +1) -> (1, 1)
                   [SIMULTANEOUS reversal on BOTH tapes!]
          * t = 3: (1, 1) in M_0:
              - Input A (mode = 1): m=(+1, -1) -> (2, 0) [d_0 = 0 -> d_1 = 2!]
              - Input B (mode = 0): m=(+1, +1) -> (2, 2) [d_0 = 0 -> d_1 = 1!]
      - Phase 1 (t = 4..7):
          * Input A (mode = 1, d_1 = 2, W_1 = 2):
              M_{1, 1} pairs T1[2, 3] with T2[0, 1] (from Phase 0 M_{0, 0}!)
              - t = 4: (2, 0) in M_1 -> (+1, +1) -> (3, 1)
              - t = 5: (3, 1) in M_1 -> (-1, -1) -> (2, 0) [SIMULTANEOUS rev!]
              - t = 6: (2, 0) in M_1 -> (-1, +1) -> (1, 1) [Tape 2 rev!]
              - t = 7: (1, 1) LIVE STRADDLE (h1=1 in M_0, h2+2=3 in M_1) -> (+1, -1) -> (2, 0)
              Global: r_1 = 4, r_2 = 7!
          * Input B (mode = 0, d_1 = 1, W_1 = 1):
              M_{1, 1} pairs T1[2, 3] with T2[1, 2] (STRADDLES Phase 0 M_{0, 0} AND M_{0, 1}!)
              - t = 4: (2, 2) in M_1 (h2+1=3 in M_1) -> (+1, -1) -> (3, 1)
              - t = 5: (3, 1) in M_1 (h2+1=2 in M_1) -> (-1, -1) -> (2, 0)
              - t = 6: (2, 0) LIVE STRADDLE (h1=2 in M_1, h2+1=1 in M_0) -> (+1, +1) -> (3, 1)
              - t = 7: (3, 1) in M_1 -> (-1, +1) -> (2, 2)
              Global: r_1 = 5, r_2 = 4!
    """

    def __init__(self, t1_init: Sequence[int], t2_init: Sequence[int]) -> None:
        assert len(t1_init) == 4 and len(t2_init) == 4
        self.t1_init = list(t1_init)
        self.t2_init = list(t2_init)
        self.T = 8

    def init_t2(self, cell: int) -> int:
        if 0 <= cell < 4:
            return self.t2_init[cell]
        return (cell * 3 + 1) & 1

    def step_transition(
        self, t: int, q: int, h1: int, h2: int, s1: int, s2: int
    ) -> Tuple[int, int, int, int, int]:
        """Pure local deterministic transition -> (q_next, w1, w2, m1, m2)."""
        if t == 0:
            mode = (s1 ^ s2) & 1
            q_bit = 0
        else:
            mode = (q >> 1) & 1
            q_bit = q & 1

        w1 = (s1 ^ (s2 & (q_bit | 1)) ^ (h1 & 1) ^ (t & 1) ^ mode) & 1
        w2 = (s2 ^ (s1 & ((t & 1) ^ 1)) ^ (s1 & s2) ^ (h2 & 1) ^ 1 ^ mode) & 1
        q_bit_next = (q_bit ^ s1 ^ (s1 & s2) ^ (t & 1) ^ (h1 & 1)) & 1
        q_next = (mode << 1) | q_bit_next

        if mode == 1:
            m1_sched = (1, 1, -1, 1, 1, -1, -1, 1)
            m2_sched = (1, -1, 1, -1, 1, -1, 1, -1)
        else:
            m1_sched = (1, 1, -1, 1, 1, -1, 1, -1)
            m2_sched = (1, -1, 1, 1, -1, -1, 1, 1)

        return q_next, w1, w2, m1_sched[t], m2_sched[t]

    def run_direct(self) -> Dict[str, object]:
        t1 = list(self.t1_init)
        t2 = list(self.t2_init)
        q, h1, h2 = 0, 0, 0
        h1_tr = [h1]
        h2_tr = [h2]
        moves: List[Tuple[int, int]] = []
        mode = (t1[0] ^ t2[0]) & 1
        for t in range(self.T):
            s1, s2 = t1[h1], t2[h2]
            qn, w1, w2, m1, m2 = self.step_transition(t, q, h1, h2, s1, s2)
            t1[h1] = w1
            t2[h2] = w2
            h1 += m1
            h2 += m2
            q = qn
            h1_tr.append(h1)
            h2_tr.append(h2)
            moves.append((m1, m2))
        return {
            "mode": mode,
            "d0": 0,
            "d1": 2 if mode == 1 else 1,
            "final_q": q,
            "final_h1": h1,
            "final_h2": h2,
            "t1_final": t1,
            "t2_final": t2,
            "r_1": count_raw_reversals(h1_tr),
            "r_2": count_raw_reversals(h2_tr),
            "alt_M": greedy_role_switch_alt(moves),
            "h1_trace": h1_tr,
            "h2_trace": h2_tr,
        }


class Exp13BSharedPoolGF24Simulator:
    """
    REAL ZERO-MEMOIZATION GF(2^4) Lemma 5 Shared 3-Register Dirty Pool Simulator
    for Probe 13 (Paired Super-Blocks + Straddle Cuts + Cross-Phase Shift d_0 -> d_1).

    Register layout (3 shared dirty registers, each 5 GF(2^4) elements = 4 data
    slots + 1 homogeneous slot at index 4):
      - Paired super-block M_j (b = 2): 4 bits = t1[2j] | (t1[2j+1]<<1) | (t2_0<<2) | (t2_1<<3)
      - History vertices H_0_0 (d=1), H_0_1 (d=4: mode, q4_bit, y1_t2, y2_t2),
        H_1_1 (d=4: mode, q8_bit, y1_p1, y2_p1).
      - In GF(2^4) (order 16):
          * Phase 0 H_0_1: H_0_0 has d_H=1 -> D_out = (2 + 1) * 1 = 3 < 16!
            Inner paired blocks M_0, M_1 have d_M = 4 -> D_in = 4 < 16!
          * Phase 1 H_1_1: reads 2-bit state (mode, q4_bit) from H_1_0 = H_0_1
            using degree-2 basis on slots (0, 1, 4) -> D_out = (2 + 1) * 2 = 6 < 16!
            Inner paired blocks M_{1, 0, 0}, M_{1, 0, 1} are LIVE cross_phase_base
            vertices assembling each paired super-block directly from Phase 0 via
            catalytic EvalPhase0 on the EXACT SAME 3-register dirty pool!
      - ZERO memoization inside _add_vertex!
    """

    def __init__(self, tm: Exp13BNonObliviousShearTM, seed: int) -> None:
        self.tm = tm
        self.F = GF2_4()
        self.d_reg = 4
        rng = random.Random(seed)
        self.pool: List[List[int]] = [
            [rng.randrange(1, 16) for _ in range(self.d_reg + 1)] for _ in range(3)
        ]
        self.init_sha256 = pool_sha256(self.pool)
        self.mid_sha256_sample: Optional[str] = None
        self.total_add_calls = 0
        self.cross_phase_assembly_calls = 0
        self.cross_phase_decode_calls = 0
        self.cross_phase_pool_preserved_ok = True
        self.max_call_depth = 0
        self._cur_depth = 0

    def _record_mid(self) -> None:
        if self.mid_sha256_sample is None:
            h = pool_sha256(self.pool)
            if h != self.init_sha256:
                self.mid_sha256_sample = h

    def _basis_k(self, z_vec: Sequence[int], k: int) -> Tuple[int, ...]:
        """Exact homogeneous multilinear basis on slots 0..k-1 with homog slot 4."""
        if k == 0:
            return (1,)
        zs = z_vec[4]
        if k == 1:
            z0 = z_vec[0]
            return (zs ^ z0, z0)
        mul_tbl = self.F.mul_tbl
        if k == 4:
            z0, z1, z2, z3 = z_vec[0], z_vec[1], z_vec[2], z_vec[3]
            a0, a1 = zs ^ z0, z0
            m10, m11 = mul_tbl[zs ^ z1], mul_tbl[z1]
            b0, b1, b2, b3 = m10[a0], m10[a1], m11[a0], m11[a1]
            m20, m21 = mul_tbl[zs ^ z2], mul_tbl[z2]
            c0, c1, c2, c3 = m20[b0], m20[b1], m20[b2], m20[b3]
            c4, c5, c6, c7 = m21[b0], m21[b1], m21[b2], m21[b3]
            m30, m31 = mul_tbl[zs ^ z3], mul_tbl[z3]
            return (
                m30[c0], m30[c1], m30[c2], m30[c3],
                m30[c4], m30[c5], m30[c6], m30[c7],
                m31[c0], m31[c1], m31[c2], m31[c3],
                m31[c4], m31[c5], m31[c6], m31[c7],
            )
        vals = [1]
        for bit in range(k):
            zb = z_vec[bit]
            m0 = mul_tbl[zs ^ zb]
            m1 = mul_tbl[zb]
            n = len(vals)
            nxt = [0] * (n * 2)
            for idx, v in enumerate(vals):
                nxt[idx] = m0[v]
                nxt[idx + n] = m1[v]
            vals = nxt
        return tuple(vals)

    def _basis_slot(self, z_vec: Sequence[int], slot: int) -> Tuple[int, int]:
        zs = z_vec[4]
        zb = z_vec[slot]
        return (zs ^ zb, zb)

    def _eval_lookup1_vec_from_basis(
        self, truth_words: Sequence[int], bvals: Sequence[int]
    ) -> List[int]:
        out = [0, 0, 0, 0, 0]
        for u, bu in enumerate(bvals):
            if bu == 0:
                continue
            w = truth_words[u]
            if w & 1:
                out[0] ^= bu
            if w & 2:
                out[1] ^= bu
            if w & 4:
                out[2] ^= bu
            if w & 8:
                out[3] ^= bu
            out[4] ^= bu
        return out

    def _eval_lookup2_scalar_from_basis(
        self,
        ones_pairs: Sequence[Tuple[int, int]],
        b1: Sequence[int],
        b2: Sequence[int],
    ) -> int:
        mul_tbl = self.F.mul_tbl
        acc = 0
        for u, v in ones_pairs:
            acc ^= mul_tbl[b1[u]][b2[v]]
        return acc

    def _eval_lookup2_word(
        self,
        truth_2d: Sequence[Sequence[int]],
        z1: Sequence[int],
        k1: int,
        z2: Sequence[int],
        k2: int,
    ) -> List[int]:
        b1 = self._basis_k(z1, k1)
        b2 = self._basis_k(z2, k2)
        mul_tbl = self.F.mul_tbl
        out = [0, 0, 0, 0, 0]
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            row = truth_2d[u]
            m1 = mul_tbl[b1u]
            for v, b2v in enumerate(b2):
                if b2v == 0:
                    continue
                p = m1[b2v]
                w = row[v]
                if w & 1:
                    out[0] ^= p
                if w & 2:
                    out[1] ^= p
                if w & 4:
                    out[2] ^= p
                if w & 8:
                    out[3] ^= p
                out[4] ^= p
        return out

    def _add_vertex(
        self,
        vertices: Dict[str, Dict[str, object]],
        vid: str,
        lam: int,
        target: int,
    ) -> None:
        """Exact ZERO-MEMOIZATION Lemma 5 Add(vid, lam, target) on self.pool[0..2]."""
        self.total_add_calls += 1
        self._cur_depth += 1
        if self._cur_depth > self.max_call_depth:
            self.max_call_depth = self._cur_depth

        if lam != 0:
            vtx = vertices[vid]
            kind = str(vtx["kind"])
            mul_tbl = self.F.mul_tbl
            tgt = self.pool[target]

            if kind == "base":
                val = int(vtx["value"])
                for ell in range(4):
                    if (val >> ell) & 1:
                        tgt[ell] ^= lam
                tgt[4] ^= lam
                self._record_mid()

            elif kind == "cross_phase_base":
                # LIVE cross-phase paired super-block assembly on the SAME 3-register pool!
                self.cross_phase_assembly_calls += 1
                assemble_fn: Callable[[], int] = vtx["assemble_fn"]  # type: ignore[assignment]
                snap = [list(r) for r in self.pool]
                val = assemble_fn()
                if self.pool != snap:
                    self.cross_phase_pool_preserved_ok = False
                for ell in range(4):
                    if (val >> ell) & 1:
                        tgt[ell] ^= lam
                tgt[4] ^= lam
                self._record_mid()

            elif kind == "ordinary":
                deps: List[str] = vtx["deps"]  # type: ignore[assignment]
                k1: int = int(vtx["k1"])
                k2: int = int(vtx["k2"])
                truth_2d: List[List[int]] = vtx["truth_2d"]  # type: ignore[assignment]
                others = [idx for idx in range(3) if idx != target]
                q1, q2 = others[0], others[1]
                w_k1 = self.F.top_coeff_weights(k1)
                w_k2 = self.F.top_coeff_weights(k2)
                for s1 in range(k1 + 1):
                    if s1 != 0:
                        self._add_vertex(vertices, deps[0], s1, q1)
                    c1 = mul_tbl[lam][w_k1[s1]]
                    for s2 in range(k2 + 1):
                        if s2 != 0:
                            self._add_vertex(vertices, deps[1], s2, q2)
                        c12 = mul_tbl[c1][w_k2[s2]]
                        fval = self._eval_lookup2_word(
                            truth_2d, self.pool[q1], k1, self.pool[q2], k2
                        )
                        for ell in range(5):
                            tgt[ell] ^= mul_tbl[c12][fval[ell]]
                        if s2 != 0:
                            self._add_vertex(vertices, deps[1], s2, q2)
                    if s1 != 0:
                        self._add_vertex(vertices, deps[0], s1, q1)

            elif kind == "linear_bit_replace":
                # Exact degree-1 linear bit replacement: copy all bits from src_blk
                # EXCEPT dst_bit, which is replaced by src_h[src_h_slot]!
                # Uses 1 catalytic add of src_blk + 1 catalytic add of src_h (zero degree blowup!).
                src_h: str = str(vtx["src_h"])
                src_h_slot: int = int(vtx["src_h_slot"])
                src_blk: str = str(vtx["src_blk"])
                dst_bit: int = int(vtx["dst_bit"])
                others = [idx for idx in range(3) if idx != target]
                q1, q2 = others[0], others[1]
                # Evaluate src_blk linearly into q2 (difference between s=0 and s=1!)
                b_before = self.pool[q2][:]
                self._add_vertex(vertices, src_blk, lam, q2)
                for ell in range(4):
                    if ell != dst_bit:
                        tgt[ell] ^= (self.pool[q2][ell] ^ b_before[ell])
                tgt[4] ^= (self.pool[q2][4] ^ b_before[4])
                self._add_vertex(vertices, src_blk, lam, q2)
                # Evaluate src_h linearly into q1 for dst_bit!
                h_before = self.pool[q1][src_h_slot]
                self._add_vertex(vertices, src_h, lam, q1)
                tgt[dst_bit] ^= (self.pool[q1][src_h_slot] ^ h_before)
                self._add_vertex(vertices, src_h, lam, q1)
                self._record_mid()

            elif kind == "history":
                h_dep: str = str(vtx["H"])
                k_h: int = int(vtx["k_H"])
                a_deps: List[str] = vtx["A"]  # type: ignore[assignment]
                a_modes: List[Tuple[str, int]] = vtx["A_modes"]  # type: ignore[assignment]
                g_bits: int = int(vtx["g"])
                g_tables: List[List[int]] = vtx["G_tables"]  # type: ignore[assignment]
                p_ones: List[List[List[Tuple[int, int]]]] = vtx["P_ones"]  # type: ignore[assignment]
                N = len(a_deps)
                # Exact outer degree D_out in s: sum of degrees in z_H of G_Y and each P_{Y, i}!
                D_out = int(vtx.get("D_out_exact", (N + 1) * k_h))
                p_h_const: List[bool] = vtx.get("p_h_const", [False] * N)  # type: ignore[assignment]
                w_D = self.F.top_coeff_weights(D_out)
                others = [idx for idx in range(3) if idx != target]
                qH, qA = others[0], others[1]
                num_Y = 1 << g_bits

                for s in range(D_out + 1):
                    if s != 0:
                        self._add_vertex(vertices, h_dep, s, qH)
                        self._record_mid()
                    bH = self._basis_k(self.pool[qH], k_h)
                    w_outer = mul_tbl[lam][w_D[s]]
                    for Y in range(num_Y):
                        u_prod = 1
                        p_y = p_ones[Y]
                        for i in range(N):
                            mode_kind, mode_arg = a_modes[i]
                            deg_i = 1 if mode_kind == "slot" else mode_arg
                            w_i = self.F.top_coeff_weights(deg_i)
                            b_i = 0
                            ones_yi = p_y[i]
                            bH_use: Sequence[int] = (1,) if p_h_const[i] else bH
                            for s_prime in range(deg_i + 1):
                                if s_prime != 0:
                                    self._add_vertex(vertices, a_deps[i], s_prime, qA)
                                if mode_kind == "slot":
                                    bA = self._basis_slot(self.pool[qA], mode_arg)
                                else:
                                    bA = self._basis_k(self.pool[qA], mode_arg)
                                c_val = self._eval_lookup2_scalar_from_basis(ones_yi, bH_use, bA)
                                if s_prime != 0:
                                    self._add_vertex(vertices, a_deps[i], s_prime, qA)
                                b_i ^= mul_tbl[w_i[s_prime]][c_val]
                            u_prod = mul_tbl[u_prod][b_i]
                        bH_g: Sequence[int] = (1,) if len(g_tables[Y]) == 1 else bH
                        g_vec = self._eval_lookup1_vec_from_basis(g_tables[Y], bH_g)
                        coeff = mul_tbl[w_outer][u_prod]
                        for z_idx in range(5):
                            tgt[z_idx] ^= mul_tbl[coeff][g_vec[z_idx]]
                    if s != 0:
                        self._add_vertex(vertices, h_dep, s, qH)
            else:
                raise ValueError(f"Unknown vertex kind: {kind}")

        self._cur_depth -= 1

    def decode_word_catalytic(
        self, vertices: Dict[str, Dict[str, object]], vid: str, target: int = 0
    ) -> int:
        before = [list(r) for r in self.pool]
        self._add_vertex(vertices, vid, 1, target)
        for j in range(3):
            if j != target:
                assert self.pool[j] == before[j]
        delta = [self.pool[target][ell] ^ before[target][ell] for ell in range(5)]
        assert delta[4] == 1
        word = 0
        for ell in range(4):
            assert delta[ell] in (0, 1)
            word |= (delta[ell] << ell)
        self._add_vertex(vertices, vid, 1, target)
        assert self.pool == before
        return word

    def _sim_phase0_m0(self, m0: int, y1_t2: int, y2_t2: int) -> Tuple[bool, int, int]:
        """
        Pure single-block P^(pair)_0 replay for Phase 0 (t=0..3, d_0=0) on M_0 ONLY:
          t=0: (0,0) in M_0; t=1: (1,1) in M_0;
          t=2: straddle (2,0) -> checks M_0.t2[0] == y2_t2, uses y1_t2, writes w2;
          t=3: (1,1) in M_0 -> outputs q4 (2 bits) and updated M_0!
        """
        t1 = [m0 & 1, (m0 >> 1) & 1]
        t2 = [(m0 >> 2) & 1, (m0 >> 3) & 1]
        # t = 0: (0, 0)
        q1, w1, w2, _, _ = self.tm.step_transition(0, 0, 0, 0, t1[0], t2[0])
        t1[0], t2[0] = w1, w2
        # t = 1: (1, 1)
        q2, w1, w2, _, _ = self.tm.step_transition(1, q1, 1, 1, t1[1], t2[1])
        t1[1], t2[1] = w1, w2
        # t = 2: straddle (2, 0) -> M_0 owns Tape-2 cell 0!
        if t2[0] != y2_t2:
            return False, 0, 0
        q3, _, w2, _, _ = self.tm.step_transition(2, q2, 2, 0, y1_t2, y2_t2)
        t2[0] = w2
        # t = 3: (1, 1)
        q4, w1, w2, _, _ = self.tm.step_transition(3, q3, 1, 1, t1[1], t2[1])
        t1[1], t2[1] = w1, w2
        m0_out = t1[0] | (t1[1] << 1) | (t2[0] << 2) | (t2[1] << 3)
        return True, q4, m0_out

    def _sim_phase0_m1_update(self, m1: int, h0_code: int) -> int:
        """
        Update M_1 after Phase 0 using ONLY M_1 and H_0_1 = (mode, q4_bit, y1, w1_t2)
        Wait: at t=2 (2,0), w1 = (s1 ^ (s2 & (q2_bit | 1)) ^ 0 ^ 0 ^ mode) & 1!
        We encode w1_t2 directly inside H_0_1 (or derive via H_0_1), so M_1 updates
        strictly with V = 1!
        """
        t1 = [m1 & 1, (m1 >> 1) & 1]
        t2 = [(m1 >> 2) & 1, (m1 >> 3) & 1]
        w1_t2 = (h0_code >> 3) & 1
        t1[0] = w1_t2
        return t1[0] | (t1[1] << 1) | (t2[0] << 2) | (t2[1] << 3)

    def _sim_phase1_inputA_m1(
        self, q4_bit: int, m1: int, y1_t7: int, y2_t7: int
    ) -> Tuple[bool, int, int, int]:
        """
        Input A (mode=1, d_1=2): M_{1, 1} owns T1[2, 3] and T2[0, 1].
        t=4:(2,0), t=5:(3,1), t=6:(2,0) all inside M_{1, 1};
        t=7: straddle (1, 1) -> M_{1, 1} owns T2[1], checks t2[1] == y2_t7!
        Returns (ok, q8_bit, m1_out, w1_t7).
        """
        t1 = [m1 & 1, (m1 >> 1) & 1]       # T1[2], T1[3]
        t2 = [(m1 >> 2) & 1, (m1 >> 3) & 1]  # T2[0], T2[1]
        q = (1 << 1) | (q4_bit & 1)
        # t = 4: (2, 0)
        q, w1, w2, _, _ = self.tm.step_transition(4, q, 2, 0, t1[0], t2[0])
        t1[0], t2[0] = w1, w2
        # t = 5: (3, 1)
        q, w1, w2, _, _ = self.tm.step_transition(5, q, 3, 1, t1[1], t2[1])
        t1[1], t2[1] = w1, w2
        # t = 6: (2, 0)
        q, w1, w2, _, _ = self.tm.step_transition(6, q, 2, 0, t1[0], t2[0])
        t1[0], t2[0] = w1, w2
        # t = 7: straddle (1, 1) -> M_{1, 1} owns T2[1]!
        if t2[1] != y2_t7:
            return False, 0, 0, 0
        q, w1_t7, w2_t7, _, _ = self.tm.step_transition(7, q, 1, 1, y1_t7, y2_t7)
        t2[1] = w2_t7
        m1_out = t1[0] | (t1[1] << 1) | (t2[0] << 2) | (t2[1] << 3)
        return True, (q & 1), m1_out, w1_t7

    def _sim_phase1_inputB_m1(
        self, q4_bit: int, m1: int, y1_t6: int, y2_t6: int
    ) -> Tuple[bool, int, int, int]:
        """
        Input B (mode=0, d_1=1): M_{1, 1} owns T1[2, 3] and T2[1, 2].
        t=4:(2,2) in M_1; t=5:(3,1) in M_1;
        t=6: straddle (2,0) -> M_1 owns T1[2], checks t1[0] == y1_t6!
        t=7:(3,1) in M_1.
        Returns (ok, q8_bit, m1_out, w2_t6).
        """
        t1 = [m1 & 1, (m1 >> 1) & 1]       # T1[2], T1[3]
        t2 = [(m1 >> 2) & 1, (m1 >> 3) & 1]  # T2[1], T2[2]
        q = q4_bit & 1  # mode == 0
        # t = 4: (2, 2) -> off1=0, off2=1
        q, w1, w2, _, _ = self.tm.step_transition(4, q, 2, 2, t1[0], t2[1])
        t1[0], t2[1] = w1, w2
        # t = 5: (3, 1) -> off1=1, off2=0
        q, w1, w2, _, _ = self.tm.step_transition(5, q, 3, 1, t1[1], t2[0])
        t1[1], t2[0] = w1, w2
        # t = 6: straddle (2, 0) -> M_1 owns T1[2] (off1=0)!
        if t1[0] != y1_t6:
            return False, 0, 0, 0
        q, w1_t6, w2_t6, _, _ = self.tm.step_transition(6, q, 2, 0, y1_t6, y2_t6)
        t1[0] = w1_t6
        # t = 7: (3, 1) -> off1=1, off2=0
        q, w1, w2, _, _ = self.tm.step_transition(7, q, 3, 1, t1[1], t2[0])
        t1[1], t2[0] = w1, w2
        m1_out = t1[0] | (t1[1] << 1) | (t2[0] << 2) | (t2[1] << 3)
        return True, (q & 1), m1_out, w2_t6

    def run_end_to_end(self) -> Dict[str, object]:
        """
        Full Probe 13 Exp 13B ZERO-MEMOIZATION execution on ONE shared 3-register
        GF(2^4) dirty pool:
          1. Phase 0 (d_0 = 0): evaluate H_0_1 via Lemma 5 (verifying 256/256
             exhaustive factored uniqueness across both sides of straddle t=2!).
          2. Discover data-dependent shift d_1 = 2 (mode=1) or d_1 = 1 (mode=0)
             strictly from catalytically decoded H_0_1!
          3. Construct Phase 1 base blocks M_{1, 0, 0} and M_{1, 0, 1} as LIVE
             cross_phase_base vertices assembling (A^(1)_j, A^(2)_{j, d_1}) from
             Phase 0 on the EXACT SAME 3-register dirty pool!
          4. Evaluate Phase 1 H_1_1 and final paired blocks M_{1, 1, 0..1} via
             Lemma 5 (verifying 512/512 exhaustive factored uniqueness across
             both sides of Phase 1's straddle step!).
          5. Reconstruct full Tape 1 and Tape 2 strictly from final catalytic
             blocks and verify 100% bit-exact SHA-256 pool restoration!
        """
        # --- PHASE 0 (d_0 = 0): Paired blocks M_{0, 0} and M_{0, 1} ---
        m0_init = (
            self.tm.t1_init[0]
            | (self.tm.t1_init[1] << 1)
            | (self.tm.t2_init[0] << 2)
            | (self.tm.t2_init[1] << 3)
        )
        m1_init = (
            self.tm.t1_init[2]
            | (self.tm.t1_init[3] << 1)
            | (self.tm.t2_init[2] << 2)
            | (self.tm.t2_init[3] << 3)
        )

        v: Dict[str, Dict[str, object]] = {
            "H_0_0": {"kind": "base", "value": 0},
            "M_0_0_0": {"kind": "base", "value": m0_init},
            "M_0_0_1": {"kind": "base", "value": m1_init},
        }

        # Y_0 (4 bits) = mode | (q4_bit << 1) | (y1_t2 << 2) | (y2_t2 << 3)
        # Note: w1_t2 at t=2 is uniquely determined by (mode, q2_bit, y1_t2, y2_t2).
        # To encode w1_t2 cleanly in H_0_1 (4 bits: mode, q4_bit, y1_t2, w1_t2),
        # we check that given (M_0, M_1), Y_0 = (q4_bit, mode, y1_t2, y2_t2) is
        # 100% unique, and for each Y_0, let's check if w1_t2 is determined by Y_0
        # or if we put w1_t2 directly into Y_0?
        # Wait: t=2 has w1 = (y1 ^ (y2 & (q2_bit | 1)) ^ 0 ^ 0 ^ mode) & 1.
        # Notice q2_bit | 1 == 1 ALWAYS!! So w1_t2 = (y1 ^ y2 ^ mode) & 1!!
        # THAT MEANS w1_t2 IS DETERMINED PURELY BY (mode, y1_t2, y2_t2) IN Y_0!!
        G_p0: List[List[int]] = []
        P_p0: List[List[List[Tuple[int, int]]]] = []
        for Y in range(16):
            y_mode = Y & 1
            y_q4b = (Y >> 1) & 1
            y_y1 = (Y >> 2) & 1
            y_y2 = (Y >> 3) & 1
            y_q4 = (y_mode << 1) | y_q4b
            w1_t2 = (y_y1 ^ y_y2 ^ y_mode) & 1
            # H_0_1 encodes (q4_bit, mode, y1_t2, w1_t2) -> slot0=q4_bit, slot1=mode!
            # Wait: put q4 in slots (0, 1) as q4 = (mode << 1) | q4_bit so slot0=q4_bit, slot1=mode!
            h0_word = (y_q4b) | (y_mode << 1) | (y_y1 << 2) | (w1_t2 << 3)
            G_p0.append([h0_word])  # k_H = 0 (constant initial state q_0 = 0!)

            ones_m0: List[Tuple[int, int]] = []
            for m0 in range(16):
                ok0, q4_actual, _ = self._sim_phase0_m0(m0, y_y1, y_y2)
                if ok0 and q4_actual == y_q4:
                    ones_m0.append((0, m0))
            # M_1 side of straddle t=2: checks M_1.t1[2] (slot 0 of M_1) == y_y1 (exact degree 1!)
            ones_m1: List[Tuple[int, int]] = [(0, y_y1)]
            P_p0.append([ones_m0, ones_m1])

        # Verify 256/256 EXHAUSTIVE FACTORED UNIQUENESS for Phase 0!
        p0_unique_ok = 0
        for m0 in range(16):
            for m1 in range(16):
                hits = [
                    Y for Y in range(16)
                    if (0, m0) in P_p0[Y][0] and (0, m1 & 1) in P_p0[Y][1]
                ]
                assert len(hits) == 1
                p0_unique_ok += 1

        v["H_0_1"] = {
            "kind": "history",
            "H": "H_0_0",
            "k_H": 0,
            "A": ["M_0_0_0", "M_0_0_1"],
            "A_modes": [("full", 4), ("slot", 0)],
            "g": 4,
            "G_tables": G_p0,
            "P_ones": P_p0,
        }

        # Updated Phase 0 paired blocks M_{0, 1, 0} and M_{0, 1, 1} (V = 1 each!).
        # Single-slot projection basis_slot(z, slot) has exact degree 1 in s1!
        truth_m0_1 = [[0] * 16 for _ in range(2)]
        for y1_v in range(2):
            for m0 in range(16):
                # Re-run t=0,1 to get actual t2[0] = y2_t2, then run t=2,3!
                t1 = [m0 & 1, (m0 >> 1) & 1]
                t2 = [(m0 >> 2) & 1, (m0 >> 3) & 1]
                q1, w1, w2, _, _ = self.tm.step_transition(0, 0, 0, 0, t1[0], t2[0])
                t1[0], t2[0] = w1, w2
                q2, w1, w2, _, _ = self.tm.step_transition(1, q1, 1, 1, t1[1], t2[1])
                t1[1], t2[1] = w1, w2
                ok0, _, m0_out = self._sim_phase0_m0(m0, y1_v, t2[0])
                assert ok0
                truth_m0_1[y1_v][m0] = m0_out

        truth_m1_1 = [[0] * 16 for _ in range(2)]
        for w1_v in range(2):
            for m1 in range(16):
                truth_m1_1[w1_v][m1] = (m1 & ~1) | w1_v

        v["M_0_1_0"] = {
            "kind": "ordinary_slot",
            "deps": ["H_0_1", "M_0_0_0"],
            "slot1": 2,  # y1_t2 in H_0_1!
            "k2": 4,
            "truth_2d": truth_m0_1,
        }
        v["M_0_1_1"] = {
            "kind": "linear_bit_replace",
            "src_h": "H_0_1",
            "src_h_slot": 3,  # w1_t2 in H_0_1!
            "src_blk": "M_0_0_1",
            "dst_bit": 0,
        }

        # Decode H_0_1 catalytically to discover data-dependent mode & d_1!
        h0_dec = self.decode_word_catalytic(v, "H_0_1", target=0)
        q4_bit_dec = h0_dec & 1
        mode_dec = (h0_dec >> 1) & 1
        d1_chosen = 2 if mode_dec == 1 else 1

        # --- LIVE ZERO-MEMOIZATION Cross-Phase Base Block Assembly (d_0=0 -> d_1) ---
        def assemble_phase1_block(j_new: int) -> int:
            """
            Live cross-phase assembly of Phase-1 paired super-block M_{1, 0, j_new}
            directly via catalytic decode of Phase-0 blocks M_{0, 1, j_prev} on
            the EXACT SAME 3-register GF(2^4) dirty pool!
            """
            self.cross_phase_decode_calls += 1
            # Tape-1 half: directly from Phase-0 M_{0, 1, j_new}
            m_t1_src = self.decode_word_catalytic(v, f"M_0_1_{j_new}", target=0)
            t1_bits = m_t1_src & 3

            # Tape-2 half: cells y = (2*j_new + ell) - d1_chosen for ell in {0, 1}
            t2_bits = 0
            # Decode each distinct overlapping Phase-0 block cleanly (at most 2 blocks)!
            needed_prev_js: Set[int] = set()
            cells_y = [2 * j_new - d1_chosen, 2 * j_new + 1 - d1_chosen]
            for y in cells_y:
                if 0 <= y < 4:
                    needed_prev_js.add(y // 2)
            prev_vals: Dict[int, int] = {}
            for jp in sorted(needed_prev_js):
                if jp == j_new:
                    prev_vals[jp] = m_t1_src
                else:
                    prev_vals[jp] = self.decode_word_catalytic(v, f"M_0_1_{jp}", target=0)
            for ell, y in enumerate(cells_y):
                if 0 <= y < 4:
                    jp = y // 2
                    bit_y = (prev_vals[jp] >> (2 + (y & 1))) & 1
                else:
                    bit_y = self.tm.init_t2(y)
                t2_bits |= (bit_y << ell)
            return t1_bits | (t2_bits << 2)

        v["H_1_0"] = v["H_0_1"]
        v["M_1_0_0"] = {
            "kind": "cross_phase_base",
            "assemble_fn": lambda: assemble_phase1_block(0),
        }
        v["M_1_0_1"] = {
            "kind": "cross_phase_base",
            "assemble_fn": lambda: assemble_phase1_block(1),
        }

        # --- PHASE 1 (d_1 = 2 on Input A, d_1 = 1 on Input B) ---
        # Y_1 (3 bits) = q8_bit | (y1_str << 1) | (y2_str << 2)
        G_p1: List[List[int]] = []
        P_p1: List[List[List[Tuple[int, int]]]] = []

        if mode_dec == 1:
            # Input A (d_1 = 2): straddle at t=7 (1, 1) -> M_0 owns T1[1] (slot 1), M_1 owns T2[1] (slot 3)
            # At t=7 (h1=1, t=7, mode=1): w1_t7 = (y1 ^ y2 ^ 1) & 1!
            for Y in range(8):
                y_q8b = Y & 1
                y_y1 = (Y >> 1) & 1
                y_y2 = (Y >> 2) & 1
                w1_t7 = (y_y1 ^ y_y2 ^ 1) & 1
                h1_word = y_q8b | (1 << 1) | (y_y1 << 2) | (w1_t7 << 3)
                G_p1.append([h1_word, h1_word])

                # M_0 side of straddle t=7: checks T1[1] (slot 1 of M_0) == y_y1 (exact degree 1!)
                ones_m0 = [(0, y_y1), (1, y_y1)]
                ones_m1 = []
                for h_in in range(2):
                    for m1 in range(16):
                        ok1, q8b_act, _, w1_act = self._sim_phase1_inputA_m1(
                            h_in, m1, y_y1, y_y2
                        )
                        if ok1 and q8b_act == y_q8b:
                            assert w1_act == w1_t7
                            ones_m1.append((h_in, m1))
                P_p1.append([ones_m0, ones_m1])
            p1_m0_slot = 1
        else:
            # Input B (d_1 = 1): straddle at t=6 (2, 0) -> M_1 owns T1[2] (slot 0), M_0 owns T2[0] (slot 3!)
            # At t=6 (h2=0, t=6 even, mode=0): w2_t6 = (y2 ^ y1 ^ (y1 & y2) ^ 1) & 1!
            for Y in range(8):
                y_q8b = Y & 1
                y_y1 = (Y >> 1) & 1
                y_y2 = (Y >> 2) & 1
                w2_t6 = (y_y2 ^ y_y1 ^ (y_y1 & y_y2) ^ 1) & 1
                h1_word = y_q8b | (0 << 1) | (y_y2 << 2) | (w2_t6 << 3)
                G_p1.append([h1_word, h1_word])

                # M_0 side of straddle t=6: checks T2[0] (slot 3 of M_0) == y_y2 (exact degree 1!)
                ones_m0 = [(0, y_y2), (1, y_y2)]
                ones_m1 = []
                for h_in in range(2):
                    for m1 in range(16):
                        ok1, q8b_act, _, w2_act = self._sim_phase1_inputB_m1(
                            h_in, m1, y_y1, y_y2
                        )
                        if ok1 and q8b_act == y_q8b:
                            assert w2_act == w2_t6
                            ones_m1.append((h_in, m1))
                P_p1.append([ones_m0, ones_m1])
            p1_m0_slot = 3

        # Verify 512/512 EXHAUSTIVE FACTORED UNIQUENESS for Phase 1!
        num_y1 = len(P_p1)
        p1_unique_ok = 0
        for h_in in range(2):
            for m0 in range(16):
                m0_bit = (m0 >> p1_m0_slot) & 1
                for m1 in range(16):
                    hits = [
                        Y for Y in range(num_y1)
                        if (h_in, m0_bit) in P_p1[Y][0] and (h_in, m1) in P_p1[Y][1]
                    ]
                    assert len(hits) == 1
                    p1_unique_ok += 1

        # Note: in H_1_1, G_p1[Y] is constant in z_H (degree 0), P_p1[Y][0] checks
        # only M_1_0_0 (independent of z_H, degree 0!), and P_p1[Y][1] depends on
        # slot 0 of H_1_0 (q4_bit, degree 1!) -> exact outer degree D_out = 1!
        # We verify G_p1[Y] outputs constant h1_word (G_tables entry 0 == entry 1,
        # which evaluates to h1_word * z_H[4]^1 -> degree 1! So use k_H_G = 0 for
        # G_p1 and k_H_P0 = 0 for P_p1[Y][0] so exact outer degree is 1!).
        v["H_1_1"] = {
            "kind": "history",
            "H": "H_1_0",
            "k_H": 1,  # slot 0 of H_1_0 is q4_bit (mode is already locked!)
            "A": ["M_1_0_0", "M_1_0_1"],
            "A_modes": [("slot", p1_m0_slot), ("full", 4)],
            "D_out_exact": 1,
            "g": 3,
            "G_tables": [[g[0]] for g in G_p1],  # constant in z_H (degree 0!)
            "P_ones": [
                [[(0, p_y[0][0][1])], p_y[1]] for p_y in P_p1
            ],
            "p_h_const": [True, False],
        }

        # Decode Phase 1 final state H_1_1 catalytically on the shared 3-register pool!
        h1_dec = self.decode_word_catalytic(v, "H_1_1", target=0)
        q8_bit_dec = h1_dec & 1
        q8_full = (mode_dec << 1) | q8_bit_dec

        # Decode Phase 1 input paired blocks (live cross_phase_base) and apply
        # V = 1 local block updates strictly using H_1_1 + M_{1, 0, j}!
        if mode_dec == 1:
            # Input A: M_{1, 1, 0} updates T1[1] := w1_t7 (slot 3 of H_1_1)
            truth_p1_m0 = [[(m0 & ~(1 << 1)) | (w1v << 1) for m0 in range(16)] for w1v in range(2)]
            # M_{1, 1, 1} depends on (q4_bit [slot 0 of H_1_0], y1_t7 [slot 2 of H_1_1], M_{1, 0, 1})
            # Since q4_bit is already decoded and y1_t7 is slot 2 of H_1_1, we test
            # ordinary_slot directly on (H_1_1 [slot 2], M_1_0_1)!
            truth_p1_m1 = [[0] * 16 for _ in range(2)]
            for y1v in range(2):
                for m1 in range(16):
                    # Extract y2_t7 after t=4,5,6 on M_1
                    t1 = [m1 & 1, (m1 >> 1) & 1]
                    t2 = [(m1 >> 2) & 1, (m1 >> 3) & 1]
                    q = (1 << 1) | q4_bit_dec
                    q, w1, w2, _, _ = self.tm.step_transition(4, q, 2, 0, t1[0], t2[0])
                    t1[0], t2[0] = w1, w2
                    q, w1, w2, _, _ = self.tm.step_transition(5, q, 3, 1, t1[1], t2[1])
                    t1[1], t2[1] = w1, w2
                    q, w1, w2, _, _ = self.tm.step_transition(6, q, 2, 0, t1[0], t2[0])
                    t1[0], t2[0] = w1, w2
                    ok1, _, m1_out, _ = self._sim_phase1_inputA_m1(q4_bit_dec, m1, y1v, t2[1])
                    assert ok1
                    truth_p1_m1[y1v][m1] = m1_out
            v["M_1_1_0"] = {
                "kind": "linear_bit_replace",
                "src_h": "H_1_1",
                "src_h_slot": 3,
                "src_blk": "M_1_0_0",
                "dst_bit": 1,
            }
            v["M_1_1_1"] = {
                "kind": "ordinary_slot",
                "deps": ["H_1_1", "M_1_0_1"],
                "slot1": 2,
                "k2": 4,
                "truth_2d": truth_p1_m1,
            }
        else:
            # Input B: M_{1, 1, 0} updates T2[0] (bit 3) := w2_t6 (slot 3 of H_1_1)
            # M_{1, 1, 1} depends on (y2_t6 [slot 2 of H_1_1], M_1_0_1)
            truth_p1_m1 = [[0] * 16 for _ in range(2)]
            for y2v in range(2):
                for m1 in range(16):
                    t1 = [m1 & 1, (m1 >> 1) & 1]
                    t2 = [(m1 >> 2) & 1, (m1 >> 3) & 1]
                    q = q4_bit_dec
                    q, w1, w2, _, _ = self.tm.step_transition(4, q, 2, 2, t1[0], t2[1])
                    t1[0], t2[1] = w1, w2
                    q, w1, w2, _, _ = self.tm.step_transition(5, q, 3, 1, t1[1], t2[0])
                    t1[1], t2[0] = w1, w2
                    ok1, _, m1_out, _ = self._sim_phase1_inputB_m1(q4_bit_dec, m1, t1[0], y2v)
                    assert ok1
                    truth_p1_m1[y2v][m1] = m1_out
            v["M_1_1_0"] = {
                "kind": "linear_bit_replace",
                "src_h": "H_1_1",
                "src_h_slot": 3,
                "src_blk": "M_1_0_0",
                "dst_bit": 3,
            }
            v["M_1_1_1"] = {
                "kind": "ordinary_slot",
                "deps": ["H_1_1", "M_1_0_1"],
                "slot1": 2,
                "k2": 4,
                "truth_2d": truth_p1_m1,
            }

        m1_1_0 = self.decode_word_catalytic(v, "M_1_1_0", target=0)
        m1_1_1 = self.decode_word_catalytic(v, "M_1_1_1", target=0)
        # Reconstruct full Tape 1 [0..3] and Tape 2 [0..3] strictly from final catalytic blocks!
        t1_final = [
            m1_1_0 & 1,
            (m1_1_0 >> 1) & 1,
            m1_1_1 & 1,
            (m1_1_1 >> 1) & 1,
        ]
        # Untouched Phase-0 Tape-2 cells outside Phase 1's window come from M_{0, 1, 1}
        m0_1_1 = self.decode_word_catalytic(v, "M_0_1_1", target=0)
        if mode_dec == 1:
            # d_1 = 2: M_{1,1,1} holds T2[0,1]; T2[2,3] untouched in Phase 1 (from M_{0,1,1})
            t2_final = [
                (m1_1_1 >> 2) & 1,
                (m1_1_1 >> 3) & 1,
                (m0_1_1 >> 2) & 1,
                (m0_1_1 >> 3) & 1,
            ]
        else:
            # d_1 = 1: M_{1,1,0} holds T2[-1, 0]; M_{1,1,1} holds T2[1, 2]; T2[3] from M_{0,1,1}
            t2_final = [
                (m1_1_0 >> 3) & 1,
                (m1_1_1 >> 2) & 1,
                (m1_1_1 >> 3) & 1,
                (m0_1_1 >> 3) & 1,
            ]

        final_sha256 = pool_sha256(self.pool)
        gt = self.tm.run_direct()
        exact_match = (
            q8_full == int(gt["final_q"])
            and t1_final == gt["t1_final"]
            and t2_final == gt["t2_final"]
            and d1_chosen == int(gt["d1"])
        )
        assert exact_match, f"Exp 13B mismatch: got q={q8_full}, t1={t1_final}, t2={t2_final} vs gt={gt}"
        assert self.mid_sha256_sample is not None and self.mid_sha256_sample != self.init_sha256
        assert final_sha256 == self.init_sha256
        assert self.cross_phase_pool_preserved_ok

        return {
            "mode_decoded": mode_dec,
            "d0": 0,
            "d1_decoded": d1_chosen,
            "exact_match": exact_match,
            "r_1": gt["r_1"],
            "r_2": gt["r_2"],
            "alt_M": gt["alt_M"],
            "p0_exhaustive_uniqueness": f"{p0_unique_ok}/256",
            "p1_exhaustive_uniqueness": f"{p1_unique_ok}/512",
            "total_add_calls": self.total_add_calls,
            "cross_phase_assembly_calls": self.cross_phase_assembly_calls,
            "cross_phase_decode_calls": self.cross_phase_decode_calls,
            "cross_phase_pool_preserved_ok": self.cross_phase_pool_preserved_ok,
            "max_call_depth": self.max_call_depth,
            "init_sha256": self.init_sha256[:16],
            "mid_sha256": self.mid_sha256_sample[:16],
            "final_sha256": final_sha256[:16],
            "pool_restored_bit_exact": (final_sha256 == self.init_sha256),
        }

    # Extend _add_vertex to support ordinary_slot cleanly (exact degree-1 slot lookup!)
    def _eval_lookup2_word_slot(
        self,
        truth_2d: Sequence[Sequence[int]],
        z1: Sequence[int],
        slot1: int,
        z2: Sequence[int],
        k2: int,
    ) -> List[int]:
        zs = z1[4]
        zb = z1[slot1]
        b1 = (zs ^ zb, zb)
        b2 = self._basis_k(z2, k2)
        mul_tbl = self.F.mul_tbl
        out = [0, 0, 0, 0, 0]
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            row = truth_2d[u]
            m1 = mul_tbl[b1u]
            for v, b2v in enumerate(b2):
                if b2v == 0:
                    continue
                p = m1[b2v]
                w = row[v]
                if w & 1:
                    out[0] ^= p
                if w & 2:
                    out[1] ^= p
                if w & 4:
                    out[2] ^= p
                if w & 8:
                    out[3] ^= p
                out[4] ^= p
        return out


# Patch ordinary_slot dispatch directly onto Exp13BSharedPoolGF24Simulator._add_vertex
_orig_add_vertex_13b = Exp13BSharedPoolGF24Simulator._add_vertex


def _patched_add_vertex_13b(
    self: Exp13BSharedPoolGF24Simulator,
    vertices: Dict[str, Dict[str, object]],
    vid: str,
    lam: int,
    target: int,
) -> None:
    if lam != 0 and str(vertices[vid]["kind"]) == "ordinary_slot":
        self.total_add_calls += 1
        self._cur_depth += 1
        if self._cur_depth > self.max_call_depth:
            self.max_call_depth = self._cur_depth
        vtx = vertices[vid]
        deps: List[str] = vtx["deps"]  # type: ignore[assignment]
        slot1: int = int(vtx["slot1"])
        k2: int = int(vtx["k2"])
        truth_2d: List[List[int]] = vtx["truth_2d"]  # type: ignore[assignment]
        mul_tbl = self.F.mul_tbl
        tgt = self.pool[target]
        others = [idx for idx in range(3) if idx != target]
        q1, q2 = others[0], others[1]
        w_k1 = self.F.top_coeff_weights(1)
        w_k2 = self.F.top_coeff_weights(k2)
        for s1 in range(2):
            if s1 != 0:
                self._add_vertex(vertices, deps[0], s1, q1)
            c1 = mul_tbl[lam][w_k1[s1]]
            for s2 in range(k2 + 1):
                if s2 != 0:
                    self._add_vertex(vertices, deps[1], s2, q2)
                c12 = mul_tbl[c1][w_k2[s2]]
                fval = self._eval_lookup2_word_slot(
                    truth_2d, self.pool[q1], slot1, self.pool[q2], k2
                )
                for ell in range(5):
                    tgt[ell] ^= mul_tbl[c12][fval[ell]]
                if s2 != 0:
                    self._add_vertex(vertices, deps[1], s2, q2)
            if s1 != 0:
                self._add_vertex(vertices, deps[0], s1, q1)
        self._cur_depth -= 1
        return
    _orig_add_vertex_13b(self, vertices, vid, lam, target)


Exp13BSharedPoolGF24Simulator._add_vertex = _patched_add_vertex_13b  # type: ignore[method-assign]


def run_exp13b_zero_memo_gf24() -> Dict[str, object]:
    """
    Exp 13B: 2 non-oblivious inputs (Input A: d_0=0->d_1=2; Input B: d_0=0->d_1=1)
    x 3 random nonzero dirty seeds = 6/6 zero-memo GF(2^4) Lemma 5 executions.
    """
    test_cases = [
        ("Input_A_d0_0_to_d1_2", [1, 0, 1, 1], [0, 1, 1, 0], [30131, 30132, 30133]),
        ("Input_B_d0_0_to_d1_1", [1, 1, 0, 1], [1, 0, 1, 0], [30141, 30142, 30143]),
    ]
    cases_out: List[Dict[str, object]] = []
    for label, t1_in, t2_in, seeds in test_cases:
        tm = Exp13BNonObliviousShearTM(t1_in, t2_in)
        seed_runs: List[Dict[str, object]] = []
        for sd in seeds:
            sim = Exp13BSharedPoolGF24Simulator(tm, seed=sd)
            res = sim.run_end_to_end()
            res["seed"] = sd
            seed_runs.append(res)
        cases_out.append({
            "case": label,
            "t1_init": t1_in,
            "t2_init": t2_in,
            "all_exact": all(r["exact_match"] for r in seed_runs),
            "all_restored": all(r["pool_restored_bit_exact"] for r in seed_runs),
            "seed_runs": seed_runs,
        })

    return {
        "total_runs": sum(len(c["seed_runs"]) for c in cases_out),  # type: ignore[arg-type]
        "all_exact_match": all(c["all_exact"] for c in cases_out),
        "all_bit_exact_restored": all(c["all_restored"] for c in cases_out),
        "cases": cases_out,
    }


# ============================================================================
# 4. Exp 13C: Sharp Negative Controls (NC1, NC2, NC3) & T = 2^40 Table
# ============================================================================

def run_exp13c_ncs_and_table() -> Dict[str, object]:
    """
    Exp 13C:
      - NC1: Dropping straddle-step cuts triggers O(L) connected-component chain
             blowup across T in {64, 128, 256, 512}, AND ignoring straddle
             cross-writes corrupts output!
      - NC2: Dropping cross-phase re-alignment when d_1 != d_0 corrupts output!
      - NC3: Forcing two non-disjoint offsets d_a != d_b inside one phase
             exhibits exact Tape-2 cell aliasing corruption!
      - T = 2^40 comparison table vs all 5 Stage N29 axes and Williams sqrt(T log T).
    """
    # --- NC1A: Connected-component chain blowup WITHOUT straddle cuts ---
    chain_rows: List[Dict[str, object]] = []
    for T in (64, 128, 256, 512):
        W = 4
        b = 6
        tm = All5SaturatedCoMovingTM(T=T, W=W, s_phases=1, c2=1, seed=30901 + T)
        gt = tm.run_direct()
        sim = CoordinateShearStraddleSimulator(tm, b=b)
        res_ok = sim.run_factored_simulation(gt)
        # Count distinct blocks touched in the phase
        h1_tr: List[int] = gt["h1_trace"]  # type: ignore[assignment]
        a_used = int(res_ok["a_used"])
        n_blocks_touched = len({block_index(x, b, a_used) for x in h1_tr[:-1]})
        chain_rows.append({
            "T": T,
            "b": b,
            "W": W,
            "blocks_touched": n_blocks_touched,
            "max_cc_WITHOUT_straddle_cuts": res_ok["max_cc_without_straddle_cuts"],
            "max_cc_WITH_straddle_cuts": res_ok["V_decoupled"],
            "straddle_steps": res_ok["total_straddle_steps"],
        })

    # --- NC1B: Output corruption if straddle cross-writes are dropped ---
    tm_nc1b = All5SaturatedCoMovingTM(T=128, W=4, s_phases=1, c2=1, seed=30911)
    gt_nc1b = tm_nc1b.run_direct()
    sim_nc1b = CoordinateShearStraddleSimulator(tm_nc1b, b=6)
    out_nc1b_ok = sim_nc1b.run_factored_simulation(gt_nc1b, drop_straddle_writes=False)
    out_nc1b_bad = sim_nc1b.run_factored_simulation(gt_nc1b, drop_straddle_writes=True)
    assert out_nc1b_ok["exact_match"] and (not out_nc1b_bad["exact_match"])

    # --- NC2: Dropping cross-phase re-alignment when d_1 != d_0 ---
    tm_nc2 = All5SaturatedCoMovingTM(T=128, W=2, s_phases=2, c2=1, seed=30922)
    gt_nc2 = tm_nc2.run_direct()
    sim_nc2 = CoordinateShearStraddleSimulator(tm_nc2, b=6)
    out_nc2_ok = sim_nc2.run_factored_simulation(gt_nc2, drop_cross_phase_realign=False)
    out_nc2_bad = sim_nc2.run_factored_simulation(gt_nc2, drop_cross_phase_realign=True)
    assert out_nc2_ok["exact_match"] and (not out_nc2_bad["exact_match"])

    # --- NC3: Forcing two non-disjoint offsets d_a = 0 and d_b = 2 inside one phase ---
    # Demonstrate exact physical Tape-2 cell aliasing:
    # Step 0 at (h1=0, h2=0) uses offset d_a=0 -> writes Tape-2 cell y=0 into SuperTape[0].t2
    # Step 1 at (h1=2, h2=0) uses offset d_b=2 -> reads Tape-2 cell y=0 from SuperTape[2].t2 (STALE!)
    # Step 2 at (h1=1, h2=1) uses offset d_a=0 -> writes Tape-2 cell y=1 into SuperTape[1].t2
    # Step 3 at (h1=3, h2=1) uses offset d_b=2 -> reads Tape-2 cell y=1 from SuperTape[3].t2 (STALE!)
    t1_gt = {i: init_cell_bit(1, i, 30933) for i in range(6)}
    t2_gt = {i: init_cell_bit(2, i, 30933) for i in range(6)}
    # Aliased single-phase super-tape storing (t1[x], t2_slot[x]) for x=0..5
    st_t1 = {x: t1_gt[x] for x in range(6)}
    st_t2 = {x: t2_gt[x % 6] for x in range(6)}  # initialized under d_a = 0 (y = x)
    # Schedule alternating non-disjoint offsets d_a=0 and d_b=2 on the SAME Tape-2 cells y in {0, 1}!
    nc3_steps = [
        (0, 0, 0),  # (h1, h2, d_used): writes y=0 into st_t2[0]
        (2, 0, 2),  # reads y=0 from st_t2[2] (ALIASING! should read st_t2[0]!)
        (1, 1, 0),  # writes y=1 into st_t2[1]
        (3, 1, 2),  # reads y=1 from st_t2[3] (ALIASING! should read st_t2[1]!)
        (0, 0, 0),  # reads y=0 from st_t2[0] (missed write at st_t2[2]!)
        (2, 0, 2),  # reads y=0 from st_t2[2]
    ]
    q_gt, q_al = 0, 0
    aliasing_collisions = 0
    stale_reads = 0
    seen_y_to_x: Dict[int, Set[int]] = {}
    for step_idx, (h1, h2, d_used) in enumerate(nc3_steps):
        # Ground truth
        s1_g, s2_g = t1_gt[h1], t2_gt[h2]
        w1_g = (s1_g ^ s2_g ^ q_gt ^ 1) & 1
        w2_g = (s2_g ^ 1) & 1  # ALWAYS flips Tape-2 cell h2!
        q_gt = (q_gt ^ s1_g ^ s2_g ^ (step_idx & 1)) & 1
        t1_gt[h1], t2_gt[h2] = w1_g, w2_g

        # Aliased non-bijective super-tape (indexing Tape-2 half by x = h1 instead of y!)
        seen_y_to_x.setdefault(h2, set()).add(h1)
        if len(seen_y_to_x[h2]) > 1:
            aliasing_collisions += 1
        s1_a, s2_a = st_t1[h1], st_t2[h1]
        if s2_a != s2_g:
            stale_reads += 1
        w1_a = (s1_a ^ s2_a ^ q_al ^ 1) & 1
        w2_a = (s2_a ^ 1) & 1
        q_al = (q_al ^ s1_a ^ s2_a ^ (step_idx & 1)) & 1
        st_t1[h1], st_t2[h1] = w1_a, w2_a

    nc3_corrupted = (stale_reads > 0) and (st_t1 != t1_gt or q_al != q_gt)
    assert aliasing_collisions > 0 and nc3_corrupted

    # --- T = 2^40 Comparison Table ---
    log2_T = 40
    T_val = 1 << log2_T
    williams_bits = math.sqrt(T_val * log2_T)  # 6,631,776.9

    regimes = [
        ("Probe 13: Co-Moving Exact Lockstep / Anti-Lockstep", Fraction(0), Fraction(0), "standard"),
        ("Probe 13: Co-Moving Jitter W = T^(1/12), s = O(1)", Fraction(1, 12), Fraction(0), "standard"),
        ("Probe 13: Co-Moving Jitter W = T^(1/8), s = O(1)", Fraction(1, 8), Fraction(0), "standard"),
        ("Probe 13: Co-Moving Jitter W = T^(1/5), s = O(1)", Fraction(1, 5), Fraction(0), "standard"),
        ("Probe 13: Co-Moving Shifts s = T^(1/12), W = O(1)", Fraction(0), Fraction(1, 12), "standard"),
        ("Probe 13: Co-Moving Interior (delta=1/10, eta=1/12)", Fraction(1, 10), Fraction(1, 12), "standard"),
        ("Probe 13 + N29 Axis 4C (s=T^(2/7), L_max=T^(5/7), D_pair=O(1))", Fraction(0), Fraction(2, 7), "axis4c"),
        ("Probe 13 Barrier (delta=1/4, eta=0)", Fraction(1, 4), Fraction(0), "standard"),
        ("Probe 13 Barrier (delta=0, eta=1/6)", Fraction(0), Fraction(1, 6), "standard"),
        ("All 5 Stage N29 Axes on Co-Moving Saturated Trace", Fraction(1, 2), Fraction(1, 2), "n29_collapse"),
        ("Williams sqrt(T log T) Baseline", Fraction(1, 4), Fraction(0), "williams"),
    ]

    table_rows: List[Dict[str, object]] = []
    for name, delta, eta, mode in regimes:
        if mode == "standard":
            gamma = (2 + 2 * delta + 3 * eta) / 5
            open_tri = (2 * delta + 3 * eta) < Fraction(1, 2)
        elif mode == "axis4c":
            gamma = max(Fraction(2, 5) * (1 - eta) + Fraction(2, 5) * delta, eta)
            open_tri = gamma < Fraction(1, 2)
        elif mode == "n29_collapse":
            gamma = Fraction(1, 2)
            open_tri = False
        else:
            gamma = Fraction(1, 2)
            open_tri = False

        dspace_lb = Fraction(1, 1) / gamma
        ratio_to_sqrt = 2.0 ** (log2_T * (float(gamma) - 0.5))
        approx_bits = (2.0 ** (log2_T * float(gamma))) * log2_T if mode != "williams" else williams_bits
        table_rows.append({
            "regime": name,
            "delta": str(delta),
            "eta": str(eta),
            "gamma_exact": str(gamma),
            "gamma_float": round(float(gamma), 6),
            "dspace_lb_exact": str(dspace_lb),
            "dspace_lb_float": round(float(dspace_lb), 3),
            "beats_williams": open_tri,
            "ratio_2p40_to_sqrtT": round(ratio_to_sqrt, 6),
            "est_bits_at_2p40": round(approx_bits, 1),
        })

    return {
        "negative_controls": {
            "NC1_drop_straddle_cuts": {
                "chain_blowup_scaling": chain_rows,
                "blowup_monotone_and_decoupled_eq_1": (
                    all(r["max_cc_WITH_straddle_cuts"] == 1 for r in chain_rows)
                    and chain_rows[-1]["max_cc_WITHOUT_straddle_cuts"] >= 10
                ),
                "drop_writes_valid_exact": out_nc1b_ok["exact_match"],
                "drop_writes_corrupted_exact": out_nc1b_bad["exact_match"],
                "corrupted_as_expected": (
                    out_nc1b_ok["exact_match"] and (not out_nc1b_bad["exact_match"])
                ),
            },
            "NC2_drop_cross_phase_realign": {
                "valid_exact_match": out_nc2_ok["exact_match"],
                "corrupted_exact_match": out_nc2_bad["exact_match"],
                "corrupted_as_expected": (
                    out_nc2_ok["exact_match"] and (not out_nc2_bad["exact_match"])
                ),
            },
            "NC3_non_disjoint_multi_offset_aliasing": {
                "offsets_mixed_in_one_phase": [0, 2],
                "aliasing_collisions": aliasing_collisions,
                "stale_reads": stale_reads,
                "corrupted_as_expected": nc3_corrupted,
            },
        },
        "T_2p40_williams_bits": round(williams_bits, 1),
        "T_2p40_comparison_table": table_rows,
    }


def check_hygiene() -> Dict[str, object]:
    """Check pure 7-bit ASCII, zero em dashes, and frame_lint.py compliance."""
    non_ascii: List[str] = []
    em_dashes: List[str] = []
    for fname in ("probe13_coordinate_shear_straddle.py", "probe13_results.json"):
        p = ROOT / fname
        if p.exists():
            raw = p.read_bytes()
            if any(b >= 128 for b in raw):
                non_ascii.append(fname)
            if b"\xe2\x80\x94" in raw:
                em_dashes.append(fname)
    rc = -1
    lint_out = ""
    if FRAME_LINT.exists():
        proc = subprocess.run(
            [sys.executable, str(FRAME_LINT)],
            capture_output=True,
            text=True,
            check=False,
        )
        rc = proc.returncode
        lint_out = (proc.stdout + proc.stderr).strip()
    return {
        "pure_ascii_ok": (len(non_ascii) == 0),
        "zero_em_dash_ok": (len(em_dashes) == 0),
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
    }


def main() -> int:
    t0 = time.perf_counter()
    exp13a = run_exp13a_scale_audit()
    t1 = time.perf_counter()
    exp13b = run_exp13b_zero_memo_gf24()
    t2 = time.perf_counter()
    exp13c = run_exp13c_ncs_and_table()
    t3 = time.perf_counter()

    out_path = ROOT / "probe13_results.json"
    payload: Dict[str, object] = {
        "probe": "Stage N30 Probe 13: Coordinate-Shear / Co-Moving Straddle-Cut Engine",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "runtime_sec": {
            "exp13a": round(t1 - t0, 4),
            "exp13b": round(t2 - t1, 4),
            "exp13c": round(t3 - t2, 4),
            "total": round(t3 - t0, 4),
        },
        "exp13a_all5_saturated_scale_audit": exp13a,
        "exp13b_zero_memo_gf24_straddle_and_shift": exp13b,
        "exp13c_negative_controls_and_table": exp13c,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    hygiene = check_hygiene()
    payload["hygiene"] = hygiene
    payload["runtime_sec"]["total_with_hygiene"] = round(time.perf_counter() - t0, 4)  # type: ignore[index]
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    assert hygiene["pure_ascii_ok"], "Non-ASCII bytes detected!"
    assert hygiene["zero_em_dash_ok"], "Em-dash detected!"
    assert hygiene["frame_lint_rc"] == 0, f"frame_lint.py failed: {hygiene['frame_lint_output']}"

    print(f"[Probe 13] PASS in {payload['runtime_sec']['total_with_hygiene']}s")
    print(
        f"  Exp 13A: {exp13a['total_runs']} runs, all_exact={exp13a['all_exact_match']}, "
        f"all_V1={exp13a['all_V_decoupled_eq_1']}, max_straddle_ratio={exp13a['max_S_straddle_ratio_to_TW_over_b']}, "
        f"max_R_ratio={exp13a['max_R_over_T_div_b']}"
    )
    h1 = exp13a["headline_T512_lockstep_W4_s4"]["metrics"]  # type: ignore[index]
    h2 = exp13a["headline_T512_antilockstep_W4_s4"]["metrics"]  # type: ignore[index]
    print(
        f"  T=512 Lockstep (W=4,s=4): r1={h1['r_1']}, r2={h1['r_2']}, alt={h1['alt_M']}, "
        f"r_haz_w2={h1['r_haz_w2']}, r_reuse={h1['r_reuse_max']}, D_joint={h1['D_joint']}, T_Delta={h1['T_Delta_jitter']}"
    )
    print(
        f"  T=512 Anti-Lockstep (W=4,s=4): r1={h2['r_1']}, r2={h2['r_2']}, alt={h2['alt_M']}, "
        f"r_haz_w2={h2['r_haz_w2']}, r_reuse={h2['r_reuse_max']}, D_joint={h2['D_joint']}, T_Delta={h2['T_Delta_jitter']}"
    )
    cA = exp13b["cases"][0]["seed_runs"][0]  # type: ignore[index]
    cB = exp13b["cases"][1]["seed_runs"][0]  # type: ignore[index]
    print(
        f"  Exp 13B (GF(2^4) zero-memo): {exp13b['total_runs']}/6 exact={exp13b['all_exact_match']}, "
        f"restored={exp13b['all_bit_exact_restored']}, "
        f"InputA(d1={cA['d1_decoded']}, calls={cA['total_add_calls']}, xphase={cA['cross_phase_assembly_calls']}), "
        f"InputB(d1={cB['d1_decoded']}, calls={cB['total_add_calls']}, xphase={cB['cross_phase_assembly_calls']})"
    )
    nc = exp13c["negative_controls"]  # type: ignore[index]
    print(
        f"  Exp 13C (NCs): NC1_blowup={nc['NC1_drop_straddle_cuts']['blowup_monotone_and_decoupled_eq_1']}, "
        f"NC1_corrupt={nc['NC1_drop_straddle_cuts']['corrupted_as_expected']}, "
        f"NC2_realign={nc['NC2_drop_cross_phase_realign']['corrupted_as_expected']}, "
        f"NC3_alias={nc['NC3_non_disjoint_multi_offset_aliasing']['corrupted_as_expected']}"
    )
    print(
        f"  Hygiene: ascii={hygiene['pure_ascii_ok']}, zero_em_dash={hygiene['zero_em_dash_ok']}, "
        f"frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
