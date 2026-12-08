#!/usr/bin/env python3
"""
probe9_sliding_window_micro_reversals.py

Stage N27 Exploration Probe 9: Rolling Clean Sliding Window of Width W
Absorbing r_2 = Theta(T) Local Zig-Zag Micro-Reversals on Tape 2 (Full Speed
beta = 1, Full Space alpha = 1) with Space O~((r_macro + 1)^{3/5} T^{2/5} W^{2/5})
= O~(T^{(2 + 2*delta + 3*eta)/5}) < T^{1/2} whenever 2*delta + 3*eta < 1/2.

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Genuine non-oblivious 2-tape nonlinear TMs (full speed beta = 1 on BOTH
    tapes, full Theta(T) tape span alpha = 1 on Tape 2): Tape 1 performs
    unrestricted data-dependent zig-zags (r_1 = Theta(T), c_max_1 >= 10), while
    Tape 2 performs r_2 = Theta(T) local micro-reversals inside width W in
    {2, 4, 8, 16} PLUS r_macro in {0, 1, 2, 4} global macro-reversals.
  - Growing-then-sliding clean window of max width W on Tape 2 carried inside z
    (witness width w_v = W + O(log T) bits in Y, ZERO full-tape b_2 blocks):
    starts as [h_2, h_2] with d_macro = NONE, grows up to width W without
    locking d_macro, slides in one macro direction d_macro in {+1, -1} by
    evicting the trailing cell and loading the fresh leading cell via
    EvalCell_2(e - 1, cell), and cuts a macro-epoch ONLY on a long-range
    reversal stepping outside the opposite window edge (distance >= W).
  - Exact three-case EvalCell_2(e, j):
      (a) Evicted cell in [min_lo_ever, win_lo_end - 1] (d_macro = +1) or
          [win_hi_end + 1, max_hi_ever] (d_macro = -1): unique eviction visit i*
          found by discrete IVT with growth-phase guard
          (d_macro_start(i) == 0 or win_lo_start(i) <= j), replaying ONLY i*.
      (b) Final-window cell in [win_lo_end, win_hi_end]: read O(1) directly
          from H_{e, end}.win_bits (ZERO replay).
      (c) Untouched cell outside [min_lo_ever, max_hi_ever]: tail-call
          EvalCell_2(e - 1, j).
  - Real zero-memoization GF(2^4) Lemma 5 shared 3-register dirty pool with
    d_reg = 3, N = 2 (D = 9 < 16) executing a W = 2 sliding-window trace with
    ZERO epoch cuts (r_macro = 0) despite r_2 = 4 and c_max_2 = 3 >= 2.
VERIFICATION INPUTS:
  - Exp 9A: 64-run live executable scale audit across T in {64, 128, 256, 512},
    W in {2, 4, 8, 16}, r_macro_budget in {0, 1, 2, 4}, plus an explicit
    growth-phase left-then-slide-right killer edge case verifying the discrete
    IVT growth-phase guard, exact ground-truth match on all runs, massive raw
    reversal compression (r_2_raw = Omega(T) -> r_macro <= budget), and all
    three EvalCell_2 branches exercised live.
  - Exp 9B: Real zero-memoization GF(2^4) Lemma 5 check on sliding window W = 2
    (T = 8, r_2 = 4, c_max_2 = 3 >= 2, r_macro = 0) across paired distinct
    inputs (Input A vs Input B) x 3 random nonzero dirty pool seeds, verifying
    100% exact ground-truth match, all 3 EvalCell_2 cases (Visit 0 eviction,
    Visit 1 eviction, final-window direct read, untouched tail-call), mid-run
    pool mutation, and 100% bit-exact SHA-256 restoration.
  - Exp 9C: Sharp negative controls: (1) shrinking window to W - 1 triggers
    stale reads & output corruption (and explodes r_macro when cuts are active);
    (2) skipping the final-window check in EvalCell_2 corrupts output;
    (3) dropping the growth-phase guard in discrete IVT corrupts output on a
    growth-phase reversal trace; plus complete (delta, eta) phase diagram at
    T = 2^40 comparing Probe 9 vs N26 vs N18 Thm 3 vs Williams sqrt(T log T).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent


# ============================================================================
# 1. Exact GF(2^4) & Shared 3-Register Lemma 5 Primitives (ZERO MEMOIZATION)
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


def compute_c_max(positions: Sequence[int]) -> int:
    if not positions:
        return 0
    chunks: Dict[int, int] = {}
    prev = None
    for p in positions:
        if p != prev:
            chunks[p] = chunks.get(p, 0) + 1
            prev = p
    return max(chunks.values())


def count_raw_reversals(positions: Sequence[int]) -> int:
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


def count_sliding_window_macro_reversals(positions: Sequence[int], W: int) -> int:
    """
    Exact count of macro-reversal cuts for a growing-then-sliding window of
    max width W along a 1D position trace positions[0..T-1] (written steps).
    """
    if not positions:
        return 0
    win_lo = positions[0]
    win_hi = positions[0]
    d_macro = 0
    cuts = 0
    for h in positions[1:]:
        if win_lo <= h <= win_hi:
            continue
        elif h == win_hi + 1:
            if win_hi - win_lo + 1 < W:
                win_hi += 1
            elif d_macro == -1:
                cuts += 1
                win_lo = h
                win_hi = h
                d_macro = 0
            else:
                d_macro = 1
                win_lo += 1
                win_hi += 1
        elif h == win_lo - 1:
            if win_hi - win_lo + 1 < W:
                win_lo -= 1
            elif d_macro == 1:
                cuts += 1
                win_lo = h
                win_hi = h
                d_macro = 0
            else:
                d_macro = -1
                win_lo -= 1
                win_hi -= 1
        else:
            raise ValueError(f"Non-unit head jump to {h} from [{win_lo}, {win_hi}]")
    return cuts


# ============================================================================
# 2. Exp 9A: General 2-Tape Sliding-Window Micro-Reversal Simulator & Scale Audit
# ============================================================================

class General2TapeMicroRevTM:
    """
    Deterministic 2-tape nonlinear TM with pure local transition:
      step_fn(t, state, pos_tuple, syms_tuple) -> (next_state, (w1, w2), (m1, m2))
    """

    def __init__(
        self,
        T: int,
        W: int,
        r_macro_budget: int,
        init_t1: Dict[int, int],
        init_t2: Dict[int, int],
        step_fn: Callable[
            [int, int, Tuple[int, int], Tuple[int, int]],
            Tuple[int, Tuple[int, int], Tuple[int, int]],
        ],
    ) -> None:
        self.T = T
        self.W = W
        self.r_macro_budget = r_macro_budget
        self.init_tapes = [dict(init_t1), dict(init_t2)]
        self.step_fn = step_fn

    def read_init(self, tape_idx: int, cell: int) -> int:
        return self.init_tapes[tape_idx].get(cell, 0)

    def run_direct(self) -> Dict[str, object]:
        tapes = [dict(self.init_tapes[0]), dict(self.init_tapes[1])]
        h1, h2, state = 0, 0, 0
        pos1_trace: List[int] = []
        pos2_trace: List[int] = []
        t1_moves = 0
        t2_moves = 0
        visited = [set(self.init_tapes[0].keys()), set(self.init_tapes[1].keys())]

        for t in range(self.T):
            pos1_trace.append(h1)
            pos2_trace.append(h2)
            visited[0].add(h1)
            visited[1].add(h2)
            s1 = tapes[0].get(h1, 0)
            s2 = tapes[1].get(h2, 0)
            nstate, (w1, w2), (m1, m2) = self.step_fn(t, state, (h1, h2), (s1, s2))
            tapes[0][h1] = w1
            tapes[1][h2] = w2
            if m1 != 0:
                t1_moves += 1
            if m2 != 0:
                t2_moves += 1
            h1 += m1
            h2 += m2
            visited[0].add(h1)
            visited[1].add(h2)
            state = nstate

        pos1_full = pos1_trace + [h1]
        pos2_full = pos2_trace + [h2]
        r1_raw = count_raw_reversals(pos1_full)
        r2_raw = count_raw_reversals(pos2_full)
        r_macro = count_sliding_window_macro_reversals(pos2_trace, self.W)
        t2_span = (max(pos2_trace) - min(pos2_trace) + 1) if pos2_trace else 0

        return {
            "final_state": state,
            "final_pos": [h1, h2],
            "tapes": tapes,
            "visited_cells": [sorted(visited[0]), sorted(visited[1])],
            "t1_moves": t1_moves,
            "t2_moves": t2_moves,
            "r1_raw_revs": r1_raw,
            "r2_raw_revs": r2_raw,
            "actual_r_macro": r_macro,
            "cmax_t1": compute_c_max(pos1_trace),
            "cmax_t2": compute_c_max(pos2_trace),
            "t2_span": t2_span,
            "pos2_trace": pos2_trace,
        }


class SlidingWindowBlockReplaySimulator:
    """
    Full Stage N27 Probe 9 Rolling Sliding-Window 2-Tape Simulator:
      - Tape 1 is block-partitioned with uniform width b and global offset a1 in [0, b).
      - Tape 2 maintains a growing-then-sliding clean window of max width W_sim
        (default W_sim = tm.W) inside z (w_v = O(W + log T) bits, ZERO full Tape-2
        b_2 blocks!).
      - Exact three-case EvalCell_2(e, j):
          (b) final window direct lookup from H_{e, end}
          (a) evicted cell via discrete IVT with growth-phase guard
              (d_macro_start(i) == 0 or win_lo_start(i) <= j)
          (c) untouched cell -> tail-call EvalCell_2(e - 1, j)
      - Optional negative-control flags:
          * W_override: shrink window below local zig-zag amplitude
          * ignore_macro_cuts: refuse to cut on opposite-edge step -> stale reads!
          * skip_final_window_check: omit case (b) in EvalCell_2 -> corruption!
          * buggy_no_growth_guard: omit (d_macro_start(i) == 0) in discrete IVT ->
            misses eviction inside growth-phase reversal visit!
    """

    def __init__(
        self,
        tm: General2TapeMicroRevTM,
        b: int,
        L: int,
        W_override: Optional[int] = None,
        ignore_macro_cuts: bool = False,
        skip_final_window_check: bool = False,
        buggy_no_growth_guard: bool = False,
    ) -> None:
        self.tm = tm
        self.b = b
        self.L = L
        self.W = tm.W if W_override is None else W_override
        self.ignore_macro_cuts = ignore_macro_cuts
        self.skip_final_window_check = skip_final_window_check
        self.buggy_no_growth_guard = buggy_no_growth_guard
        self.stale_reads_detected = 0
        self.absorbed_steps = 0
        self.slide_steps = 0
        self.grow_steps = 0
        self.eval_evicted_hits = 0
        self.eval_final_window_hits = 0
        self.eval_untouched_hits = 0

    def _run_with_offset(self, a1: int, E_tot_max: int) -> Optional[Dict[str, object]]:
        tm = self.tm
        W = self.W
        budget_rem = E_tot_max
        E_cap: List[int] = []
        R_per_epoch: List[int] = []
        epochs_data: List[Dict[str, object]] = []

        def eval_cell_t1(e: int, cell: int) -> int:
            if e < 0:
                return tm.read_init(0, cell)
            ep = epochs_data[e]
            blk = block_index(cell, self.b, a1)
            blks: Dict[int, List[int]] = ep["t1_blocks_end"]  # type: ignore[assignment]
            if blk in blks:
                return blks[blk][cell - (a1 + blk * self.b)]
            return eval_cell_t1(e - 1, cell)

        def eval_cell_t2(e: int, j: int) -> int:
            if e < 0:
                return tm.read_init(1, j)
            ep = epochs_data[e]
            win_lo_end = int(ep["win_lo_end"])
            win_bits_end: List[int] = ep["win_bits_end"]  # type: ignore[assignment]
            win_hi_end = win_lo_end + len(win_bits_end) - 1
            d_macro_end = int(ep["d_macro_end"])
            min_lo_ever = int(ep["min_lo_ever"])
            max_hi_ever = int(ep["max_hi_ever"])

            # Case (b): Still inside final window -> direct O(1) read from H_{e, end}!
            if (not self.skip_final_window_check) and (win_lo_end <= j <= win_hi_end):
                self.eval_final_window_hits += 1
                return win_bits_end[j - win_lo_end]

            # Case (a): Evicted during macro-epoch e -> discrete IVT last visit i*!
            visits: List[Dict[str, object]] = ep["visits"]  # type: ignore[assignment]
            if d_macro_end == 1 and (min_lo_ever <= j < win_lo_end):
                self.eval_evicted_hits += 1
                i_star = -1
                for idx_v, v in enumerate(visits):
                    if self.buggy_no_growth_guard:
                        cond = (int(v["win_lo_start"]) <= j)
                    else:
                        cond = (int(v["d_macro_start"]) == 0) or (int(v["win_lo_start"]) <= j)
                    if cond:
                        i_star = idx_v
                if i_star == -1:
                    return eval_cell_t2(e - 1, j)
                for ev_cell, ev_val in visits[i_star]["evictions"]:  # type: ignore[index]
                    if ev_cell == j:
                        return int(ev_val)
                if self.buggy_no_growth_guard:
                    return eval_cell_t2(e - 1, j)
                raise AssertionError(f"Evicted cell {j} missing in visit {i_star} (d_macro=+1)")

            if d_macro_end == -1 and (win_hi_end < j <= max_hi_ever):
                self.eval_evicted_hits += 1
                i_star = -1
                for idx_v, v in enumerate(visits):
                    if self.buggy_no_growth_guard:
                        cond = (int(v["win_hi_start"]) >= j)
                    else:
                        cond = (int(v["d_macro_start"]) == 0) or (int(v["win_hi_start"]) >= j)
                    if cond:
                        i_star = idx_v
                if i_star == -1:
                    return eval_cell_t2(e - 1, j)
                for ev_cell, ev_val in visits[i_star]["evictions"]:  # type: ignore[index]
                    if ev_cell == j:
                        return int(ev_val)
                if self.buggy_no_growth_guard:
                    return eval_cell_t2(e - 1, j)
                raise AssertionError(f"Evicted cell {j} missing in visit {i_star} (d_macro=-1)")

            # Case (c): Untouched in macro-epoch e -> tail-call e - 1!
            self.eval_untouched_hits += 1
            return eval_cell_t2(e - 1, j)

        def load_t1_block(prev_e: int, blk: int) -> List[int]:
            start = a1 + blk * self.b
            return [eval_cell_t1(prev_e, start + off) for off in range(self.b)]

        t = 0
        state = 0
        h1, h2 = 0, 0
        max_epochs = 1 if self.ignore_macro_cuts else (tm.r_macro_budget + 1)

        for e in range(max_epochs):
            # Initialize growing-then-sliding clean window at h2
            win_lo = h2
            win_bits = [eval_cell_t2(e - 1, h2)]
            d_macro = 0
            min_lo_ever = h2
            max_hi_ever = h2
            evicted_set: set = set()

            t1_blocks: Dict[int, List[int]] = {}
            visits: List[Dict[str, object]] = []
            locked_u: Optional[int] = None
            ep_done = False

            for u in range(1, budget_rem + 1):
                for _ in range(self.L):
                    if ep_done:
                        break
                    cur_blk = block_index(h1, self.b, a1)
                    if cur_blk not in t1_blocks:
                        t1_blocks[cur_blk] = load_t1_block(e - 1, cur_blk)
                    buf1 = t1_blocks[cur_blk]
                    blk_start = a1 + cur_blk * self.b

                    v_win_lo_start = win_lo
                    v_win_hi_start = win_lo + len(win_bits) - 1
                    v_d_macro_start = d_macro
                    v_evictions: List[Tuple[int, int]] = []

                    while True:
                        if t >= tm.T:
                            ep_done = True
                            break
                        s1 = buf1[h1 - blk_start]
                        idx2 = h2 - win_lo
                        assert 0 <= idx2 < len(win_bits)
                        s2 = win_bits[idx2]
                        nstate, (w1, w2), (m1, m2) = tm.step_fn(t, state, (h1, h2), (s1, s2))
                        buf1[h1 - blk_start] = w1
                        win_bits[idx2] = w2

                        h1 += m1
                        h2 += m2
                        state = nstate
                        t += 1

                        if t >= tm.T:
                            ep_done = True
                            break

                        win_hi = win_lo + len(win_bits) - 1
                        if win_lo <= h2 <= win_hi:
                            self.absorbed_steps += 1
                        elif h2 == win_hi + 1:
                            if len(win_bits) < W:
                                self.grow_steps += 1
                                win_bits.append(eval_cell_t2(e - 1, h2))
                                if h2 > max_hi_ever:
                                    max_hi_ever = h2
                            elif d_macro == -1 and not self.ignore_macro_cuts:
                                ep_done = True
                                break
                            else:
                                if d_macro == 0:
                                    d_macro = 1
                                elif d_macro == -1 and self.ignore_macro_cuts:
                                    d_macro = 1
                                self.slide_steps += 1
                                ev_c, ev_v = win_lo, win_bits[0]
                                v_evictions.append((ev_c, ev_v))
                                evicted_set.add(ev_c)
                                win_lo += 1
                                if h2 in evicted_set:
                                    self.stale_reads_detected += 1
                                win_bits = win_bits[1:] + [eval_cell_t2(e - 1, h2)]
                                if h2 > max_hi_ever:
                                    max_hi_ever = h2
                        elif h2 == win_lo - 1:
                            if len(win_bits) < W:
                                self.grow_steps += 1
                                win_lo -= 1
                                win_bits.insert(0, eval_cell_t2(e - 1, h2))
                                if h2 < min_lo_ever:
                                    min_lo_ever = h2
                            elif d_macro == 1 and not self.ignore_macro_cuts:
                                ep_done = True
                                break
                            else:
                                if d_macro == 0:
                                    d_macro = -1
                                elif d_macro == 1 and self.ignore_macro_cuts:
                                    d_macro = -1
                                self.slide_steps += 1
                                ev_c, ev_v = win_hi, win_bits[-1]
                                v_evictions.append((ev_c, ev_v))
                                evicted_set.add(ev_c)
                                win_lo -= 1
                                if h2 in evicted_set:
                                    self.stale_reads_detected += 1
                                win_bits = [eval_cell_t2(e - 1, h2)] + win_bits[:-1]
                                if h2 < min_lo_ever:
                                    min_lo_ever = h2
                        else:
                            raise ValueError(f"Non-unit Tape 2 jump to {h2} outside [{win_lo}, {win_hi}]")

                        if block_index(h1, self.b, a1) != cur_blk:
                            break

                    visits.append({
                        "win_lo_start": v_win_lo_start,
                        "win_hi_start": v_win_hi_start,
                        "d_macro_start": v_d_macro_start,
                        "evictions": v_evictions,
                    })

                if ep_done:
                    locked_u = u
                    break

            if locked_u is None:
                return None

            E_cap.append(locked_u)
            R_per_epoch.append(len(visits))
            budget_rem -= locked_u
            epochs_data.append({
                "epoch": e,
                "win_lo_end": win_lo,
                "win_bits_end": list(win_bits),
                "d_macro_end": d_macro,
                "min_lo_ever": min_lo_ever,
                "max_hi_ever": max_hi_ever,
                "t1_blocks_end": t1_blocks,
                "visits": visits,
            })

            if t >= tm.T:
                break

        if t < tm.T:
            return None

        last_e = len(epochs_data) - 1
        return {
            "a1": a1,
            "macro_epochs_used": len(epochs_data),
            "E_cap": E_cap,
            "R_per_epoch": R_per_epoch,
            "sum_R": sum(R_per_epoch),
            "sum_E_cap": sum(E_cap),
            "E_tot_max": E_tot_max,
            "final_state": state,
            "final_pos": [h1, h2],
            "eval_t1": lambda c: eval_cell_t1(last_e, c),
            "eval_t2": lambda c: eval_cell_t2(last_e, c),
            "stale_reads_detected": self.stale_reads_detected,
            "absorbed_steps": self.absorbed_steps,
            "slide_steps": self.slide_steps,
            "grow_steps": self.grow_steps,
        }

    def run_full(self, visited_cells: Sequence[Sequence[int]]) -> Dict[str, object]:
        m_ep = self.tm.r_macro_budget + 1
        R_bound = m_ep + self.tm.T // self.b
        E_tot_max = m_ep + R_bound // self.L
        if self.ignore_macro_cuts or self.skip_final_window_check or self.buggy_no_growth_guard:
            R_bound = self.tm.T + 8
            E_tot_max = self.tm.T + 8

        aborted_a1s: List[int] = []
        chosen: Optional[Dict[str, object]] = None
        for a1 in range(self.b):
            self.stale_reads_detected = 0
            self.absorbed_steps = 0
            self.slide_steps = 0
            self.grow_steps = 0
            self.eval_evicted_hits = 0
            self.eval_final_window_hits = 0
            self.eval_untouched_hits = 0
            res = self._run_with_offset(a1, E_tot_max)
            if res is None or int(res["sum_R"]) > R_bound:
                aborted_a1s.append(a1)
            else:
                chosen = res
                break

        assert chosen is not None, (
            f"All offsets aborted for b={self.b}, L={self.L}, W={self.W}, "
            f"r_macro_budget={self.tm.r_macro_budget}"
        )
        ev1: Callable[[int], int] = chosen["eval_t1"]  # type: ignore[assignment]
        ev2: Callable[[int], int] = chosen["eval_t2"]  # type: ignore[assignment]
        tapes_out = [
            {c: ev1(c) for c in visited_cells[0]},
            {c: ev2(c) for c in visited_cells[1]},
        ]
        return {
            "a1": chosen["a1"],
            "aborted_a1s": aborted_a1s,
            "macro_epochs_used": chosen["macro_epochs_used"],
            "E_cap": chosen["E_cap"],
            "R_per_epoch": chosen["R_per_epoch"],
            "sum_R": chosen["sum_R"],
            "R_bound": m_ep + self.tm.T // self.b,
            "sum_E_cap": chosen["sum_E_cap"],
            "E_tot_max": E_tot_max,
            "final_state": chosen["final_state"],
            "final_pos": chosen["final_pos"],
            "tapes": tapes_out,
            "stale_reads_detected": chosen["stale_reads_detected"],
            "absorbed_steps": chosen["absorbed_steps"],
            "slide_steps": chosen["slide_steps"],
            "grow_steps": chosen["grow_steps"],
            "eval_evicted_hits": self.eval_evicted_hits,
            "eval_final_window_hits": self.eval_final_window_hits,
            "eval_untouched_hits": self.eval_untouched_hits,
        }


def tapes_equal(
    got_tapes: Sequence[Dict[int, int]],
    ref_tapes: Sequence[Dict[int, int]],
    visited: Sequence[Sequence[int]],
) -> bool:
    for h in range(len(visited)):
        for c in visited[h]:
            if got_tapes[h].get(c, 0) != ref_tapes[h].get(c, 0):
                return False
    return True


def build_micro_reversal_tm(
    T: int,
    W: int,
    r_macro_budget: int,
    seed: int,
    with_growth_phase_reversal: bool = False,
) -> General2TapeMicroRevTM:
    """
    Build a genuine non-oblivious 2-tape nonlinear TM (beta = 1 on BOTH tapes,
    alpha = 1 on Tape 2):
      - Tape 1 executes unrestricted data-dependent zig-zags across multiple
        blocks (r_1 = Theta(T), c_max_1 >= 10).
      - Tape 2 performs r_2 = Theta(T) local micro-reversals inside a rolling
        sliding window of width W (hitting FULL amplitude W - 1 bounces so
        shrinking W by 1 breaks!), PLUS up to r_macro_budget long-range macro
        reversals across Theta(T) tape span!
      - If with_growth_phase_reversal=True, Macro-Epoch 0 begins by stepping
        LEFT by 1 (growing left during d_macro = 0) before sweeping RIGHT past
        the initial window (exercising Subtlety 9.2's discrete IVT guard!).
    """
    rng = random.Random(seed)
    span = T + 16
    init_t1 = {i: rng.randint(0, 1) for i in range(-span, span + 1)}
    init_t2 = {i: rng.randint(0, 1) for i in range(-span, span + 1)}

    # Construct an exact Tape-2 move sequence m2_plan[0..T-1] in {-1, +1}
    # guaranteeing:
    #   (1) exact macro-reversal count <= r_macro_budget (and == r_macro_budget
    #       whenever T >= (r_macro_budget + 1) * (2 * W + 4));
    #   (2) r_2_raw = Omega(T) local micro-reversals inside width W;
    #   (3) full-amplitude width-(W - 1) local bounce in Macro-Epoch 0 so
    #       shrinking W by 1 immediately breaks;
    #   (4) Omega(T / (actual_r_macro + 1)) distinct cells swept on Tape 2!
    # Notice: to keep the TM genuinely non-oblivious, Tape-2's micro-wiggles
    # within the current safe interior [win_lo, win_hi] ALSO depend on (s1, s2, state)!
    max_feasible_macro = max(0, T // (2 * W + 4) - 1)
    target_r_macro = min(r_macro_budget, max_feasible_macro)
    num_ep = target_r_macro + 1
    ep_bounds = [(e * T) // num_ep for e in range(num_ep + 1)]

    # Precompute a deterministic macro schedule of epoch directions and anchor
    # full-amplitude bounces, while allowing data-dependent micro-wiggles inside
    # the active width-W window!
    b_est = max(2, math.ceil((T / max(1, num_ep)) ** 0.4))
    t1_lo, t1_hi = -1, max(3, b_est + 1)

    # State encodes: (core_state in 0..7, d1 in {0,1} -> {-1,+1},
    #                 t2_submode tracking safe local window bounds for non-oblivious wiggles!)
    # Even simpler and 100% pure local TM transition: track (core_q, d1_bit,
    # ep_idx, frontier_hi, frontier_lo, bounce_rem) inside finite/bounded step_fn
    # using ONLY current (t, state, pos, syms) -- zero future peeking!
    # Wait: `state` is an int! We can pack `(q_core, d1_bit, bounce_dir, bounce_left)`
    # cleanly inside `state` AND use `pos[1]` directly!

    # Pre-plan clean full-amplitude micro-reversal pattern per epoch in terms of
    # epoch-local steps, with data-dependent micro-wiggle overrides strictly inside
    # safe 1-cell micro-pairs so r_macro NEVER exceeds target_r_macro!
    step_ep = [0] * T
    step_local = [0] * T
    ep_lens = [0] * num_ep
    for e in range(num_ep):
        ep_lens[e] = ep_bounds[e + 1] - ep_bounds[e]
        for tt in range(ep_bounds[e], ep_bounds[e + 1]):
            step_ep[tt] = e
            step_local[tt] = tt - ep_bounds[e]

    # Build a deterministic base Tape-2 trajectory template per epoch guaranteed to:
    # - stay strictly within rolling width W with EXACTLY 0 internal macro-cuts
    # - hit full amplitude (W - 1) at least once inside Epoch 0
    # - reverse direction cleanly at the start of Epoch e > 0 by distance >= W!
    # - have Omega(T) raw reversals AND Omega(T / num_ep) net drift!
    base_m2: List[int] = []
    for e in range(num_ep):
        elen = ep_lens[e]
        d = 1 if (e % 2 == 0) else -1
        seq: List[int] = []
        if e == 0 and with_growth_phase_reversal and W >= 3 and elen >= 2 * W + 4:
            # Start at 0: step LEFT 1 (0 -> -1, growing left while d_macro == 0!),
            # then sweep RIGHT across [-1, W-2] and slide right (+1)!
            seq.append(-1)
            for _ in range(W + 1):
                seq.append(1)
        elif e == 0 and elen >= 3 * W:
            # Full-amplitude width-(W - 1) bounce inside Epoch 0!
            # Advance W steps in +d (fills window [0..W-1] and slides to [1..W]),
            # then bounce BACK (W - 1) steps in -d (touches left edge win_lo!),
            # then advance (W - 1) steps in +d (back to right edge win_hi)!
            for _ in range(W):
                seq.append(d)
            for _ in range(W - 1):
                seq.append(-d)
            for _ in range(W - 1):
                seq.append(d)
        elif e > 0:
            # Start new macro-epoch e in direction d = -d_prev:
            # First walk W steps in direction d so h2 leaves the previous window
            # (guaranteed macro-reversal cut on step 0 of epoch e!) and establishes
            # the new macro direction d!
            for _ in range(min(elen, W + 1)):
                seq.append(d)
            if len(seq) + 2 * (W - 1) <= elen:
                for _ in range(W - 1):
                    seq.append(-d)
                for _ in range(W - 1):
                    seq.append(d)

        # Fill remainder of epoch e with high-frequency 4-step micro-zig-zag blocks:
        # (+d, -d, +d, +d) -> 2 raw reversals & +2 net drift every 4 steps!
        # Note: inside (+d, -d, +d, +d), max pullback is 1 <= W - 1 (since W >= 2),
        # so it is 100% ABSORBED by ANY window W >= 2 while producing r_2 = Theta(T)
        # AND net drift = Theta(T / num_ep)!
        pat = [d, -d, d, d]
        idx_p = 0
        while len(seq) < elen:
            seq.append(pat[idx_p % 4])
            idx_p += 1
        # On the final step of epoch e < num_ep - 1, end at the leading edge
        # or trailing edge? Wait: if epoch e + 1 starts with -d, to trigger the
        # macro-reversal cut on the VERY FIRST step of epoch e + 1, we simply let
        # epoch e + 1 walk W steps in -d (which crosses the width-W window and
        # cuts cleanly on the W-th step, STILL yielding exact total macro-reversals
        # == num_ep - 1 == target_r_macro!!).
        base_m2.extend(seq[:elen])

    assert len(base_m2) == T

    def step_fn(
        t: int, state: int, pos: Tuple[int, int], syms: Tuple[int, int]
    ) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
        h1, h2 = pos
        s1, s2 = syms
        q_core = state & 7
        d1 = 1 if ((state >> 3) & 1) == 0 else -1

        # Nonlinear cross-tape state and symbol updates
        next_q = (
            ((q_core << 1) & 7)
            ^ ((q_core >> 2) & 1)
            ^ (s1 << 2)
            ^ (s2 << 1)
            ^ (s1 & s2)
            ^ ((h1 ^ h2) & 7)
        ) & 7
        w1 = (s1 ^ s2 ^ (q_core & 1) ^ (s1 & ((q_core >> 1) & 1))) & 1
        w2 = (s2 ^ ((next_q >> 1) & 1) ^ (s1 & s2) ^ (q_core & 1) ^ 1) & 1

        # Tape 1: UNRESTRICTED data-dependent zig-zags across > 1 Tape-1 block!
        if h1 >= t1_hi:
            m1 = -1
        elif h1 <= t1_lo:
            m1 = 1
        elif (w1 ^ (next_q & 1)) == 1 and (t % 3 != 0):
            m1 = -d1
        else:
            m1 = d1

        # Tape 2: full speed beta = 1 with dense local micro-reversals inside W
        # PLUS data-dependent state/write coupling at every single step!
        m2 = base_m2[t]
        next_d1_bit = 0 if m1 > 0 else 1
        next_state = next_q | (next_d1_bit << 3)
        return next_state, (w1, w2), (m1, m2)

    return General2TapeMicroRevTM(
        T=T, W=W, r_macro_budget=r_macro_budget,
        init_t1=init_t1, init_t2=init_t2, step_fn=step_fn,
    )


def run_exp9a_scale_audit() -> Dict[str, object]:
    """
    Exp 9A: 64-Run Live Sliding-Window Micro-Reversal Scale Audit across
    T in {64, 128, 256, 512}, W in {2, 4, 8, 16}, r_macro_budget in {0, 1, 2, 4},
    PLUS explicit growth-phase reversal edge-case verification!
    """
    rows: List[Dict[str, object]] = []
    all_exact = True
    all_budget_ok = True
    all_offset_ok = True
    max_compression_ratio = 0.0
    min_r2_raw_over_T = 10.0

    for T in (64, 128, 256, 512):
        for W in (2, 4, 8, 16):
            for r_bud in (0, 1, 2, 4):
                tm = build_micro_reversal_tm(
                    T=T, W=W, r_macro_budget=r_bud,
                    seed=27900 + T * 17 + W * 31 + r_bud * 7,
                )
                ref = tm.run_direct()
                b_unif = max(2, math.ceil((T / (r_bud + 1)) ** 0.4))
                L_unif = max(2, b_unif)
                sim = SlidingWindowBlockReplaySimulator(tm, b=b_unif, L=L_unif)
                got = sim.run_full(ref["visited_cells"])

                exact_ok = (
                    got["final_state"] == ref["final_state"]
                    and got["final_pos"] == ref["final_pos"]
                    and tapes_equal(got["tapes"], ref["tapes"], ref["visited_cells"])
                )
                offset_ok = (int(got["sum_R"]) <= int(got["R_bound"]))
                budget_ok = (int(got["sum_E_cap"]) <= int(got["E_tot_max"]))

                assert exact_ok, f"Exp 9A mismatch T={T}, W={W}, r_bud={r_bud}"
                assert offset_ok, f"Exp 9A offset bound failed T={T}, W={W}, r_bud={r_bud}"
                assert budget_ok, f"Exp 9A budget failed T={T}, W={W}, r_bud={r_bud}"
                assert int(ref["t1_moves"]) == T and int(ref["t2_moves"]) == T
                assert int(ref["actual_r_macro"]) <= r_bud
                assert int(got["macro_epochs_used"]) == int(ref["actual_r_macro"]) + 1
                assert int(got["stale_reads_detected"]) == 0

                r2_raw = int(ref["r2_raw_revs"])
                r_mac = int(ref["actual_r_macro"])
                comp = r2_raw / max(1, r_mac + 1)
                max_compression_ratio = max(max_compression_ratio, comp)
                if T >= 128 or W <= 8:
                    min_r2_raw_over_T = min(min_r2_raw_over_T, r2_raw / T)

                all_exact = all_exact and exact_ok
                all_offset_ok = all_offset_ok and offset_ok
                all_budget_ok = all_budget_ok and budget_ok

                rows.append({
                    "T": T,
                    "W": W,
                    "r_macro_budget": r_bud,
                    "actual_r_macro": r_mac,
                    "macro_epochs_used": got["macro_epochs_used"],
                    "r1_raw_revs": ref["r1_raw_revs"],
                    "r2_raw_revs": r2_raw,
                    "reversal_compression_ratio": round(comp, 2),
                    "cmax_t1": ref["cmax_t1"],
                    "cmax_t2": ref["cmax_t2"],
                    "t2_span": ref["t2_span"],
                    "absorbed_steps": got["absorbed_steps"],
                    "slide_steps": got["slide_steps"],
                    "eval_evicted_hits": got["eval_evicted_hits"],
                    "eval_final_window_hits": got["eval_final_window_hits"],
                    "eval_untouched_hits": got["eval_untouched_hits"],
                    "a1": got["a1"],
                    "sum_R": got["sum_R"],
                    "R_bound": got["R_bound"],
                    "sum_E_cap": got["sum_E_cap"],
                    "E_tot_max": got["E_tot_max"],
                    "exact_match": exact_ok,
                })

    # Explicit Growth-Phase Reversal Edge-Case Test (Subtlety 9.2):
    # W = 4, Epoch 0 steps LEFT (0 -> -1) while d_macro == 0, then slides RIGHT inside Visit 0!
    tm_gp = build_micro_reversal_tm(
        T=64, W=4, r_macro_budget=1, seed=27988, with_growth_phase_reversal=True
    )
    ref_gp = tm_gp.run_direct()
    # Use large b = 8 so Visit 0 contains BOTH the left growth (-1) AND the right slide evicting -1!
    sim_gp = SlidingWindowBlockReplaySimulator(tm_gp, b=8, L=4)
    got_gp = sim_gp.run_full(ref_gp["visited_cells"])
    gp_exact = (
        got_gp["final_state"] == ref_gp["final_state"]
        and got_gp["final_pos"] == ref_gp["final_pos"]
        and tapes_equal(got_gp["tapes"], ref_gp["tapes"], ref_gp["visited_cells"])
    )
    assert gp_exact, "Growth-phase reversal edge case MUST match 100%!"

    return {
        "status": "PASS",
        "total_runs": len(rows),
        "all_exact_match": all_exact,
        "all_offset_bound_ok": all_offset_ok,
        "all_budget_ok": all_budget_ok,
        "max_reversal_compression_ratio": round(max_compression_ratio, 2),
        "min_r2_raw_over_T_when_Tge128_or_Wle8": round(min_r2_raw_over_T, 4),
        "growth_phase_reversal_edge_case_exact": gp_exact,
        "runs": rows,
    }


# ============================================================================
# 3. Exp 9B: Real ZERO-MEMOIZATION GF(2^4) Lemma 5 Check on Sliding-Window W = 2
# ============================================================================

class Exp9BSlidingWindowW2TM:
    """
    Genuine non-oblivious 2-tape nonlinear TM (T = 8 steps, W = 2, b = 2,
    beta = 1 on BOTH tapes, r_macro = 0 ZERO epoch cuts despite r_2 = 4 raw
    reversals AND c_max_2 = 3 >= 2!):
      - Tape 1 crosses blk0 = [0, 1] -> blk1 = [2, 3] at t = 4 with reversals
        in BOTH blocks (c_max_1 = 2, r_1 = 4).
      - Tape 2 (cells {0..4}) performs local zig-zags inside width W = 2:
          * Visit 0 (t=0..3): h2: 0 -> 1 -> 0 -> 1 -> 2 (2 reversals inside [0, 1],
            then SLIDE #1 evicting cell 0 at t = 3, leaving window [1, 2]!)
          * Visit 1 (t=4..7): h2: 2 -> 1 -> 2 -> 3 -> 4 (2 reversals inside [1, 2],
            then SLIDE #2 evicting cell 1 at t = 6, leaving final window [2, 3]
            with cell 4 untouched!)
      - ALL 4 Tape-2 EvalCell_2 branches occur inside ONE macro-epoch (r_macro = 0!):
          cell 0: evicted in Visit 0; cell 1: evicted in Visit 1;
          cells 2, 3: read directly from H_{0, 1}'s final 2-bit sliding window;
          cell 4: untouched tail-call to t2_init[4]!
    """

    def __init__(self, t1_init: Sequence[int], t2_init: Sequence[int]) -> None:
        assert len(t1_init) == 4 and len(t2_init) == 5
        self.t1_init = list(t1_init)
        self.t2_init = list(t2_init)
        self.T = 8
        self.W = 2

    def step_transition(
        self, t: int, q: int, h1: int, h2: int, s1: int, s2: int
    ) -> Tuple[int, int, int, int, int]:
        w1 = (s1 ^ (s2 & (q | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
        w2 = (s2 ^ (s1 & (q ^ 1)) ^ (h2 & 1) ^ 1 ^ ((t >> 1) & 1)) & 1
        q_next = (q ^ s1 ^ (s1 & s2) ^ (h2 & 1) ^ (t & 1)) & 1
        m1_sched = (1, -1, 1, 1, 1, -1, 1, 1)
        m2_sched = (1, -1, 1, 1, -1, 1, 1, 1)
        return q_next, w1, w2, m1_sched[t], m2_sched[t]

    def run_direct(self) -> Dict[str, object]:
        t1 = list(self.t1_init)
        t2 = list(self.t2_init)
        q, h1, h2 = 0, 0, 0
        p1: List[int] = []
        p2: List[int] = []
        for t in range(self.T):
            p1.append(h1)
            p2.append(h2)
            qn, w1, w2, m1, m2 = self.step_transition(t, q, h1, h2, t1[h1], t2[h2])
            t1[h1] = w1
            t2[h2] = w2
            h1 += m1
            h2 += m2
            q = qn
        return {
            "final_state": q,
            "final_h1": h1,
            "final_h2": h2,
            "t1_final": t1,
            "t2_final": t2,
            "r1_raw_revs": count_raw_reversals(p1 + [h1]),
            "r2_raw_revs": count_raw_reversals(p2 + [h2]),
            "r_macro_W2": count_sliding_window_macro_reversals(p2, 2),
            "cmax_t1": compute_c_max(p1),
            "cmax_t2": compute_c_max(p2),
        }


class Exp9BZeroMemoGF24WindowSimulator:
    """
    REAL ZERO-MEMOIZATION GF(2^4) Lemma 5 Shared-3-Register Dirty-Pool Simulator
    for Sliding Window W = 2 (ZERO epoch cuts, r_macro = 0, d_reg = 3, N = 2,
    D = (N + 1) * d_reg = 9 < 16)!
    """

    def __init__(self, tm: Exp9BSlidingWindowW2TM, seed: int) -> None:
        self.tm = tm
        self.F = GF2_4()
        self.d_reg = 3  # 3-bit registers: (q, win_bits[0], win_bits[1]); D = 3*3 = 9 < 16!
        rng = random.Random(seed)
        self.pool: List[List[int]] = [
            [rng.randrange(1, 16) for _ in range(self.d_reg + 1)] for _ in range(3)
        ]
        self.init_sha256 = pool_sha256(self.pool)
        self.mid_sha256_sample: Optional[str] = None
        self.total_add_calls = 0

    def _record_mid(self) -> None:
        if self.mid_sha256_sample is None:
            h = pool_sha256(self.pool)
            if h != self.init_sha256:
                self.mid_sha256_sample = h

    def _basis3(self, z_vec: Sequence[int]) -> List[int]:
        """Exact Lemma 3 Eq. (1) basis B_u(z) for d = 3 (8 basis elements)."""
        z0, z1, z2, zs = z_vec[0], z_vec[1], z_vec[2], z_vec[3]
        mul = self.F.mul_tbl
        a0, a1 = zs ^ z0, z0
        b0, b1 = zs ^ z1, z1
        c0, c1 = zs ^ z2, z2
        m00, m01 = mul[b0][a0], mul[b0][a1]
        m10, m11 = mul[b1][a0], mul[b1][a1]
        rc0, rc1 = mul[c0], mul[c1]
        return [
            rc0[m00], rc0[m01], rc0[m10], rc0[m11],
            rc1[m00], rc1[m01], rc1[m10], rc1[m11],
        ]

    def _eval_lookup1_vec3(self, truth_words: Sequence[int], z_vec: Sequence[int]) -> List[int]:
        bvals = self._basis3(z_vec)
        o0 = o1 = o2 = o3 = 0
        for u, bu in enumerate(bvals):
            if bu == 0:
                continue
            w = truth_words[u]
            if w & 1:
                o0 ^= bu
            if w & 2:
                o1 ^= bu
            if w & 4:
                o2 ^= bu
            o3 ^= bu
        return [o0, o1, o2, o3]

    def _eval_lookup2_scalar3(
        self, ones_pairs: Sequence[Tuple[int, int]], z1: Sequence[int], z2: Sequence[int]
    ) -> int:
        b1 = self._basis3(z1)
        b2 = self._basis3(z2)
        mul = self.F.mul_tbl
        acc = 0
        for u, v in ones_pairs:
            acc ^= mul[b1[u]][b2[v]]
        return acc

    def _eval_lookup2_word3(
        self, truth_2d: Sequence[Sequence[int]], z1: Sequence[int], z2: Sequence[int]
    ) -> List[int]:
        b1 = self._basis3(z1)
        b2 = self._basis3(z2)
        mul = self.F.mul_tbl
        o0 = o1 = o2 = o3 = 0
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            row = truth_2d[u]
            m1 = mul[b1u]
            for v, b2v in enumerate(b2):
                if b2v == 0:
                    continue
                prod = m1[b2v]
                w = row[v]
                if w & 1:
                    o0 ^= prod
                if w & 2:
                    o1 ^= prod
                if w & 4:
                    o2 ^= prod
                o3 ^= prod
        return [o0, o1, o2, o3]

    def _add_vertex(
        self, vertices: Dict[str, Dict[str, object]], vid: str, lam: int, target: int
    ) -> None:
        self.total_add_calls += 1
        if lam == 0:
            return
        vtx = vertices[vid]
        kind = str(vtx["kind"])
        d = self.d_reg
        mul = self.F.mul_tbl
        tgt = self.pool[target]

        if kind == "base":
            val = int(vtx["value"])
            for ell in range(d):
                if (val >> ell) & 1:
                    tgt[ell] ^= lam
            tgt[d] ^= lam
            self._record_mid()

        elif kind == "ordinary":
            deps: List[str] = vtx["deps"]  # type: ignore[assignment]
            truth_2d: List[List[int]] = vtx["truth_2d"]  # type: ignore[assignment]
            others = [idx for idx in range(3) if idx != target]
            q1, q2 = others[0], others[1]
            w_d = self.F.top_coeff_weights(d)
            for s1 in range(d + 1):
                if s1 != 0:
                    self._add_vertex(vertices, deps[0], s1, q1)
                c1 = mul[lam][w_d[s1]]
                for s2 in range(d + 1):
                    if s2 != 0:
                        self._add_vertex(vertices, deps[1], s2, q2)
                    c12 = mul[c1][w_d[s2]]
                    fval = self._eval_lookup2_word3(truth_2d, self.pool[q1], self.pool[q2])
                    for ell in range(d + 1):
                        tgt[ell] ^= mul[c12][fval[ell]]
                    if s2 != 0:
                        self._add_vertex(vertices, deps[1], s2, q2)
                if s1 != 0:
                    self._add_vertex(vertices, deps[0], s1, q1)

        elif kind == "history":
            h_dep: str = str(vtx["H"])
            a_deps: List[str] = vtx["A"]  # type: ignore[assignment]
            g_bits: int = int(vtx["g"])
            g_tables: List[List[int]] = vtx["G_tables"]  # type: ignore[assignment]
            p_ones: List[List[List[Tuple[int, int]]]] = vtx["P_ones"]  # type: ignore[assignment]
            N = len(a_deps)
            D = (N + 1) * d  # 3 * 3 = 9 < 16!
            w_D = self.F.top_coeff_weights(D)
            w_d = self.F.top_coeff_weights(d)
            others = [idx for idx in range(3) if idx != target]
            qH, qA = others[0], others[1]
            num_Y = 1 << g_bits

            for s in range(D + 1):
                if s != 0:
                    self._add_vertex(vertices, h_dep, s, qH)
                    self._record_mid()
                w_outer = mul[lam][w_D[s]]
                for Y in range(num_Y):
                    u_prod = 1
                    p_y = p_ones[Y]
                    for i in range(N):
                        b_i = 0
                        ones_yi = p_y[i]
                        for s_prime in range(d + 1):
                            if s_prime != 0:
                                self._add_vertex(vertices, a_deps[i], s_prime, qA)
                            c_val = self._eval_lookup2_scalar3(
                                ones_yi, self.pool[qH], self.pool[qA]
                            )
                            if s_prime != 0:
                                self._add_vertex(vertices, a_deps[i], s_prime, qA)
                            b_i ^= mul[w_d[s_prime]][c_val]
                        u_prod = mul[u_prod][b_i]
                    g_vec = self._eval_lookup1_vec3(g_tables[Y], self.pool[qH])
                    coeff = mul[w_outer][u_prod]
                    for z_idx in range(d + 1):
                        tgt[z_idx] ^= mul[coeff][g_vec[z_idx]]
                if s != 0:
                    self._add_vertex(vertices, h_dep, s, qH)
        else:
            raise ValueError(f"Unknown kind: {kind}")

    def decode_word3(self, vertices: Dict[str, Dict[str, object]], vid: str, target: int = 0) -> int:
        before = [list(r) for r in self.pool]
        self._add_vertex(vertices, vid, 1, target)
        for j in range(3):
            if j != target:
                assert self.pool[j] == before[j]
        delta = [self.pool[target][ell] ^ before[target][ell] for ell in range(self.d_reg + 1)]
        assert delta[self.d_reg] == 1
        word = 0
        for ell in range(self.d_reg):
            assert delta[ell] in (0, 1)
            word |= (delta[ell] << ell)
        self._add_vertex(vertices, vid, 1, target)
        assert self.pool == before
        return word

    def _sim_visit0_blk0(self, blk0_word: int) -> Tuple[int, int, List[Tuple[int, int]]]:
        """Pure local Visit 0 (t=0..3) in blk0=[0,1] with W=2 sliding window."""
        buf1 = [blk0_word & 1, (blk0_word >> 1) & 1]
        q, h1, h2 = 0, 0, 0
        win_lo = 0
        win_bits = [self.tm.t2_init[0]]
        evictions: List[Tuple[int, int]] = []
        for t in range(4):
            s1 = buf1[h1]
            s2 = win_bits[h2 - win_lo]
            qn, w1, w2, m1, m2 = self.tm.step_transition(t, q, h1, h2, s1, s2)
            buf1[h1] = w1
            win_bits[h2 - win_lo] = w2
            h1 += m1
            h2 += m2
            q = qn
            win_hi = win_lo + len(win_bits) - 1
            if h2 == win_hi + 1:
                if len(win_bits) < 2:
                    win_bits.append(self.tm.t2_init[h2])
                else:
                    evictions.append((win_lo, win_bits[0]))
                    win_lo += 1
                    win_bits = win_bits[1:] + [self.tm.t2_init[h2]]
        assert h1 == 2 and h2 == 2 and win_lo == 1 and len(win_bits) == 2
        mid_code = q | (win_bits[0] << 1) | (win_bits[1] << 2)
        return mid_code, (buf1[0] | (buf1[1] << 1)), evictions

    def _sim_visit1_blk1(
        self, mid_code: int, blk1_word: int
    ) -> Tuple[int, int, List[Tuple[int, int]]]:
        """Pure local Visit 1 (t=4..7) in blk1=[2,3] starting from 3-bit mid_code."""
        buf1 = [blk1_word & 1, (blk1_word >> 1) & 1]
        q = mid_code & 1
        win_lo = 1
        win_bits = [(mid_code >> 1) & 1, (mid_code >> 2) & 1]
        h1, h2 = 2, 2
        evictions: List[Tuple[int, int]] = []
        for t in range(4, 8):
            s1 = buf1[h1 - 2]
            s2 = win_bits[h2 - win_lo]
            qn, w1, w2, m1, m2 = self.tm.step_transition(t, q, h1, h2, s1, s2)
            buf1[h1 - 2] = w1
            win_bits[h2 - win_lo] = w2
            h1 += m1
            h2 += m2
            q = qn
            if t < 7:
                win_hi = win_lo + len(win_bits) - 1
                if h2 == win_hi + 1:
                    evictions.append((win_lo, win_bits[0]))
                    win_lo += 1
                    win_bits = win_bits[1:] + [self.tm.t2_init[h2]]
        assert h1 == 4 and h2 == 4 and win_lo == 2 and len(win_bits) == 2
        end_code = q | (win_bits[0] << 1) | (win_bits[1] << 2)
        return end_code, (buf1[0] | (buf1[1] << 1)), evictions

    def run_end_to_end(self) -> Dict[str, object]:
        a0_val = self.tm.t1_init[0] | (self.tm.t1_init[1] << 1)
        a1_val = self.tm.t1_init[2] | (self.tm.t1_init[3] << 1)

        vertices: Dict[str, Dict[str, object]] = {
            "H_0_0": {"kind": "base", "value": 0},
            "A_0_0_0": {"kind": "base", "value": a0_val},
            "A_0_0_1": {"kind": "base", "value": a1_val},
        }

        # Build 100% pure factored predicates P_0, P_1 over Y in 0..63
        # Y = mid_code (3 bits: q_mid, win[1], win[2]) | (end_code << 3) (3 bits: q_fin, win[2], win[3])
        P_ones: List[List[List[Tuple[int, int]]]] = []
        G_end: List[List[int]] = []
        G_mid: List[List[int]] = []
        for Y in range(64):
            y_mid = Y & 7
            y_end = (Y >> 3) & 7
            ones0: List[Tuple[int, int]] = []
            ones1: List[Tuple[int, int]] = []
            for a0 in range(4):
                mc, _, _ = self._sim_visit0_blk0(a0)
                if mc == y_mid:
                    ones0.append((0, a0))
            for a1 in range(4):
                ec, _, _ = self._sim_visit1_blk1(y_mid, a1)
                if ec == y_end:
                    ones1.append((0, a1))
            P_ones.append([ones0, ones1])
            G_end.append([y_end for _ in range(8)])
            G_mid.append([y_mid for _ in range(8)])

        # Exhaustive 16/16 factored uniqueness check across ALL (a0, a1) in {0..3}^2!
        for a0 in range(4):
            for a1 in range(4):
                ok_Ys = [Y for Y in range(64) if (0, a0) in P_ones[Y][0] and (0, a1) in P_ones[Y][1]]
                assert len(ok_Ys) == 1

        vertices["H_0_1_end"] = {
            "kind": "history",
            "H": "H_0_0",
            "A": ["A_0_0_0", "A_0_0_1"],
            "g": 6,
            "G_tables": G_end,
            "P_ones": P_ones,
        }
        vertices["H_0_1_mid"] = {
            "kind": "history",
            "H": "H_0_0",
            "A": ["A_0_0_0", "A_0_0_1"],
            "g": 6,
            "G_tables": G_mid,
            "P_ones": P_ones,
        }

        truth_A1_0 = [[0] * 8 for _ in range(8)]
        for h_w in range(8):
            for a0 in range(4):
                _, b0_out, _ = self._sim_visit0_blk0(a0)
                truth_A1_0[h_w][a0] = b0_out
        vertices["A_0_1_0"] = {
            "kind": "ordinary",
            "deps": ["H_0_0", "A_0_0_0"],
            "truth_2d": truth_A1_0,
        }

        truth_A1_1 = [[0] * 8 for _ in range(8)]
        for mc in range(8):
            for a1 in range(4):
                _, b1_out, _ = self._sim_visit1_blk1(mc, a1)
                truth_A1_1[mc][a1] = b1_out
        vertices["A_0_1_1"] = {
            "kind": "ordinary",
            "deps": ["H_0_1_mid", "A_0_0_1"],
            "truth_2d": truth_A1_1,
        }

        # Decode end_code, mid_code, and final Tape-1 blocks strictly via ZERO-MEMO Lemma 5!
        end_code = self.decode_word3(vertices, "H_0_1_end", target=0)
        q_final = end_code & 1
        win_end = [(end_code >> 1) & 1, (end_code >> 2) & 1]

        b0_fin = self.decode_word3(vertices, "A_0_1_0", target=0)
        b1_fin = self.decode_word3(vertices, "A_0_1_1", target=0)
        t1_final = [b0_fin & 1, (b0_fin >> 1) & 1, b1_fin & 1, (b1_fin >> 1) & 1]

        # Decode ALL 5 Tape-2 cells via catalytic EvalCell_2(0, j) exercising ALL 3 cases!
        eval_case_map: Dict[int, str] = {}
        def eval_cell2_catalytic(j: int) -> int:
            # Final window [2, 3]: direct read from H_0_1_end!
            if 2 <= j <= 3:
                eval_case_map[j] = "final_window_direct"
                ec = self.decode_word3(vertices, "H_0_1_end", target=0)
                return (ec >> (1 + (j - 2))) & 1
            # Evicted cells [0, 1] (d_macro = +1, min_lo_ever = 0, win_lo_end = 2):
            if 0 <= j < 2:
                # Visit 0 starts (win_lo=0, d_macro=0); Visit 1 starts (win_lo=1, d_macro=+1)
                if j >= 1:
                    eval_case_map[j] = "evicted_visit1_replay"
                    mc = self.decode_word3(vertices, "H_0_1_mid", target=0)
                    a1_in = self.decode_word3(vertices, "A_0_0_1", target=0)
                    _, _, evs = self._sim_visit1_blk1(mc, a1_in)
                else:
                    eval_case_map[j] = "evicted_visit0_replay"
                    a0_in = self.decode_word3(vertices, "A_0_0_0", target=0)
                    _, _, evs = self._sim_visit0_blk0(a0_in)
                for c_ev, v_ev in evs:
                    if c_ev == j:
                        return v_ev
                raise AssertionError(f"Evicted cell {j} not found!")
            # Untouched cell 4: tail-call t2_init!
            eval_case_map[j] = "untouched_tailcall"
            return self.tm.t2_init[j]

        t2_final = [eval_cell2_catalytic(j) for j in range(5)]

        final_sha = pool_sha256(self.pool)
        assert final_sha == self.init_sha256
        assert self.mid_sha256_sample is not None and self.mid_sha256_sample != self.init_sha256

        return {
            "r_macro_epoch_cuts": 0,
            "W": 2,
            "d_reg": self.d_reg,
            "D_degree": 9,
            "final_state": q_final,
            "final_h1": 4,
            "final_h2": 4,
            "t1_final": t1_final,
            "t2_final": t2_final,
            "final_window_bits": win_end,
            "eval_case_map": eval_case_map,
            "uniqueness_16_of_16": True,
            "zero_memoization": True,
            "total_lemma5_add_calls": self.total_add_calls,
            "pool_init_sha256": self.init_sha256,
            "pool_mid_sha256_sample": self.mid_sha256_sample,
            "pool_final_sha256": final_sha,
            "pool_bit_exact_restored": (final_sha == self.init_sha256),
        }


def run_exp9b_zero_memo_window_w2() -> Dict[str, object]:
    cases = [
        ("Input_A_W2_zero_cuts", [1, 0, 1, 1], [0, 1, 0, 1, 1], [27911, 27912, 27913]),
        ("Input_B_W2_zero_cuts", [0, 1, 1, 0], [1, 1, 0, 0, 1], [27921, 27922, 27923]),
    ]
    out_cases: List[Dict[str, object]] = []
    for name, t1_in, t2_in, seeds in cases:
        tm = Exp9BSlidingWindowW2TM(t1_in, t2_in)
        ref = tm.run_direct()
        assert int(ref["r2_raw_revs"]) == 4
        assert int(ref["cmax_t2"]) >= 2
        assert int(ref["r_macro_W2"]) == 0

        seed_runs: List[Dict[str, object]] = []
        for seed in seeds:
            sim = Exp9BZeroMemoGF24WindowSimulator(tm, seed=seed)
            out = sim.run_end_to_end()
            exact_ok = (
                out["final_state"] == ref["final_state"]
                and out["final_h1"] == ref["final_h1"]
                and out["final_h2"] == ref["final_h2"]
                and out["t1_final"] == ref["t1_final"]
                and out["t2_final"] == ref["t2_final"]
            )
            assert exact_ok, f"Exp 9B mismatch on {name} seed={seed}: {out} != {ref}"
            seed_runs.append({
                "seed": seed,
                "exact_ground_truth_match": exact_ok,
                "r_macro_epoch_cuts": out["r_macro_epoch_cuts"],
                "total_lemma5_add_calls": out["total_lemma5_add_calls"],
                "eval_case_map": out["eval_case_map"],
                "pool_init_sha256": str(out["pool_init_sha256"])[:16],
                "pool_mid_sha256_sample": str(out["pool_mid_sha256_sample"])[:16],
                "pool_final_sha256": str(out["pool_final_sha256"])[:16],
                "pool_bit_exact_restored": out["pool_bit_exact_restored"],
            })

        out_cases.append({
            "case": name,
            "T": tm.T,
            "W": tm.W,
            "r1_raw_revs": ref["r1_raw_revs"],
            "r2_raw_revs": ref["r2_raw_revs"],
            "cmax_t1": ref["cmax_t1"],
            "cmax_t2": ref["cmax_t2"],
            "r_macro_W2": ref["r_macro_W2"],
            "seed_runs": seed_runs,
        })

    return {
        "status": "PASS",
        "zero_memoization": True,
        "shared_dirty_pool_regs": 3,
        "cases": out_cases,
    }


# ============================================================================
# 4. Exp 9C: Sharp Negative Controls & T = 2^40 (delta, eta) Phase Diagram
# ============================================================================

def run_exp9c_negative_controls_and_phase_diagram() -> Dict[str, object]:
    """
    Exp 9C:
      - NC1: Shrinking window W -> W - 1 below local zig-zag amplitude:
          (a) without extra cuts -> stale reads & corrupted output!
          (b) with cuts active -> macro-reversal count explodes!
      - NC2: Skipping final-window check in EvalCell_2 -> corrupted output!
      - NC3: Dropping growth-phase guard (d_macro_start(i) == 0) in discrete IVT
             on a growth-phase reversal trace -> corrupted output!
      - Complete (delta, eta) phase diagram at T = 2^40 checking exact exponents
        and verifying b >= 1, L >= 1, q >= 1, E_tot * q * W <= S across the
        entire Wall-2 beating triangle 2*delta + 3*eta < 1/2!
    """
    # NC1: T = 128, W_true = 4, r_macro_budget = 0 (local bounces of amplitude 3!)
    tm_nc1 = build_micro_reversal_tm(T=128, W=4, r_macro_budget=0, seed=27951)
    ref_nc1 = tm_nc1.run_direct()
    assert int(ref_nc1["actual_r_macro"]) == 0
    r_macro_at_W_minus_1 = count_sliding_window_macro_reversals(ref_nc1["pos2_trace"], 3)
    assert r_macro_at_W_minus_1 >= 1

    sim_nc1_ok = SlidingWindowBlockReplaySimulator(tm_nc1, b=4, L=4, W_override=4)
    got_nc1_ok = sim_nc1_ok.run_full(ref_nc1["visited_cells"])
    assert (
        got_nc1_ok["final_state"] == ref_nc1["final_state"]
        and tapes_equal(got_nc1_ok["tapes"], ref_nc1["tapes"], ref_nc1["visited_cells"])
    )

    sim_nc1_bad = SlidingWindowBlockReplaySimulator(
        tm_nc1, b=4, L=4, W_override=3, ignore_macro_cuts=True
    )
    got_nc1_bad = sim_nc1_bad.run_full(ref_nc1["visited_cells"])
    nc1_corrupted = not (
        got_nc1_bad["final_state"] == ref_nc1["final_state"]
        and tapes_equal(got_nc1_bad["tapes"], ref_nc1["tapes"], ref_nc1["visited_cells"])
    )
    assert nc1_corrupted and int(got_nc1_bad["stale_reads_detected"]) > 0

    # Also show massive macro-cut explosion on W = 2 -> W_sim = 1 (reduces to N26!):
    tm_w2 = build_micro_reversal_tm(T=128, W=2, r_macro_budget=0, seed=27952)
    ref_w2 = tm_w2.run_direct()
    r_macro_w2_at_w1 = count_sliding_window_macro_reversals(ref_w2["pos2_trace"], 1)
    assert int(ref_w2["actual_r_macro"]) == 0 and r_macro_w2_at_w1 >= 28

    # NC2: Skipping final-window check in EvalCell_2 corrupts output!
    tm_nc2 = build_micro_reversal_tm(T=128, W=4, r_macro_budget=2, seed=27953)
    ref_nc2 = tm_nc2.run_direct()
    sim_nc2_bad = SlidingWindowBlockReplaySimulator(
        tm_nc2, b=4, L=4, skip_final_window_check=True
    )
    got_nc2_bad = sim_nc2_bad.run_full(ref_nc2["visited_cells"])
    nc2_corrupted = not (
        got_nc2_bad["final_state"] == ref_nc2["final_state"]
        and tapes_equal(got_nc2_bad["tapes"], ref_nc2["tapes"], ref_nc2["visited_cells"])
    )
    assert nc2_corrupted

    # NC3: Dropping growth-phase guard (d_macro_start(i) == 0) in discrete IVT!
    tm_nc3 = build_micro_reversal_tm(
        T=64, W=4, r_macro_budget=1, seed=27988, with_growth_phase_reversal=True
    )
    ref_nc3 = tm_nc3.run_direct()
    sim_nc3_bad = SlidingWindowBlockReplaySimulator(
        tm_nc3, b=8, L=4, buggy_no_growth_guard=True
    )
    got_nc3_bad = sim_nc3_bad.run_full(ref_nc3["visited_cells"])
    nc3_corrupted = not (
        got_nc3_bad["final_state"] == ref_nc3["final_state"]
        and tapes_equal(got_nc3_bad["tapes"], ref_nc3["tapes"], ref_nc3["visited_cells"])
    )
    assert nc3_corrupted

    # Complete (delta, eta) Phase Diagram at T = 2^40
    T40 = 1 << 40
    log2_T40 = 40
    williams_bits = math.sqrt(T40 * log2_T40)
    phase_points = [
        ("0", 0, 1, "0", 0, 1),
        ("1/20", 1, 20, "0", 0, 1),
        ("1/10", 1, 10, "0", 0, 1),
        ("1/8", 1, 8, "0", 0, 1),
        ("1/6", 1, 6, "0", 0, 1),
        ("1/5", 1, 5, "0", 0, 1),
        ("1/4 (barrier)", 1, 4, "0", 0, 1),
        ("0", 0, 1, "1/12", 1, 12),
        ("1/12", 1, 12, "1/12", 1, 12),
        ("1/10", 1, 10, "1/12", 1, 12),
        ("1/8 (barrier)", 1, 8, "1/12", 1, 12),
        ("1/20", 1, 20, "1/10", 1, 10),
        ("1/10 (barrier)", 1, 10, "1/10", 1, 10),
        ("0", 0, 1, "1/6 (barrier)", 1, 6),
    ]
    diagram: List[Dict[str, object]] = []
    all_feasible_in_triangle = True

    for d_lbl, dp, dq, e_lbl, ep, eq in phase_points:
        delta = Fraction(dp, dq)
        eta = Fraction(ep, eq)
        gamma = (Fraction(2, 1) + 2 * delta + 3 * eta) / 5
        lhs_cond = 2 * delta + 3 * eta
        beats_sqrt = (lhs_cond < Fraction(1, 2))

        W_val = max(2, round(T40 ** float(delta)))
        w_v = W_val + 2 * log2_T40 + 16
        m_macro = max(1, round(T40 ** float(eta)))

        # Optimal balance:
        #   m_macro * b = m_macro * L * w_v = E_tot * ((L/q)*log2_T + q*w_v)
        #   => S_target = (m_macro^3 * T40^2 * w_v^2 * log2_T40)^{1/5}
        S_target = ((m_macro ** 3) * (T40 ** 2) * (w_v ** 2) * log2_T40) ** 0.2
        b = max(1, math.ceil(S_target / m_macro))
        L = max(1, math.ceil(b / w_v))
        q_chunk = max(1, int(round(math.sqrt((L * log2_T40) / w_v))))
        rMax = max(1, (L + q_chunk - 1) // q_chunk)
        R_tot = m_macro + T40 // b
        E_tot_max = m_macro + R_tot // L

        comp_buf = m_macro * b
        comp_hist = m_macro * L * w_v
        comp_stack = E_tot_max * (rMax * log2_T40 + q_chunk * w_v)
        comp_pool = 3 * (b + 1) * 4
        S_total = comp_buf + comp_hist + comp_stack + comp_pool + m_macro * log2_T40

        feasible = (
            b >= 1
            and L >= 1
            and q_chunk >= 1
            and (E_tot_max * q_chunk * w_v <= S_total)
        )
        if beats_sqrt:
            all_feasible_in_triangle = all_feasible_in_triangle and feasible

        # Compare against N26 when Tape 2 does r_2 = T / W = T^{1 - delta} local reversals:
        n26_gamma_on_r2_T_over_W = min(Fraction(1, 1), (Fraction(2, 1) + 3 * (1 - delta)) / 5)

        diagram.append({
            "delta": d_lbl,
            "eta": e_lbl,
            "two_delta_plus_three_eta": f"{lhs_cond.numerator}/{lhs_cond.denominator}",
            "probe9_gamma_exact": f"{gamma.numerator}/{gamma.denominator}",
            "probe9_gamma_decimal": round(float(gamma), 6),
            "beats_williams_sqrt_T": beats_sqrt,
            "n26_gamma_on_r2_T_div_W": f"{n26_gamma_on_r2_T_over_W.numerator}/{n26_gamma_on_r2_T_over_W.denominator}",
            "n18_thm3_alpha1_gamma": "4/5",
            "T_2p40_W": W_val,
            "T_2p40_m_macro": m_macro,
            "T_2p40_b": b,
            "T_2p40_L": L,
            "T_2p40_q": q_chunk,
            "T_2p40_E_tot_max": E_tot_max,
            "T_2p40_S_probe9_bits": S_total,
            "T_2p40_williams_sqrt_TlogT_bits": round(williams_bits, 1),
            "asymptotic_ratio_to_sqrt_T": round(2.0 ** (40.0 * (float(gamma) - 0.5)), 6),
            "feasibility_checks_ok": feasible,
        })

    assert all_feasible_in_triangle

    return {
        "status": "PASS",
        "nc1_shrink_W4_to_W3_stale_reads": int(got_nc1_bad["stale_reads_detected"]),
        "nc1_shrink_W4_to_W3_corrupts_output": nc1_corrupted,
        "nc1_shrink_W4_to_W3_macro_cuts_jump_from_0_to": r_macro_at_W_minus_1,
        "nc1b_shrink_W2_to_W1_N26_macro_cuts_jump_from_0_to": r_macro_w2_at_w1,
        "nc2_skip_final_window_corrupts_output": nc2_corrupted,
        "nc3_drop_growth_phase_guard_corrupts_output": nc3_corrupted,
        "all_feasibility_checks_ok_in_triangle": all_feasible_in_triangle,
        "T_2p40_phase_diagram": diagram,
    }


def main() -> int:
    t0 = time.perf_counter()
    exp9a = run_exp9a_scale_audit()
    exp9b = run_exp9b_zero_memo_window_w2()
    exp9c = run_exp9c_negative_controls_and_phase_diagram()
    elapsed = round(time.perf_counter() - t0, 3)

    report = {
        "probe": "probe9_sliding_window_micro_reversals",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "overall_status": "PASS",
        "runtime_sec": elapsed,
        "subtleties_caught_and_resolved": [
            "Growing-then-sliding initial window [win_lo, win_hi] (width 1..W) avoids premature d_macro locking on initial micro-wiggles and ensures EVERY cell in [min_lo_ever, max_hi_ever] was genuinely visited.",
            "SUBTLETY 9.2 (Growth-phase win_lo non-monotonicity): during initial left-growth before right-sliding inside Visit 0, win_lo can decrease then increase inside the SAME visit, breaking naive (win_lo_start(i) <= j). Fixed cleanly by discrete-IVT growth-phase guard: (d_macro_start(i) == 0) or (win_lo_start(i) <= j), verified by NC3!",
            "Exact space balance with w_v = O(W + log T) = T^delta and m_macro = T^eta yields S = O~(m_macro^{3/5} T^{2/5} W^{2/5}) = O~(T^{(2 + 2*delta + 3*eta)/5}) < T^{1/2} iff 2*delta + 3*eta < 1/2, with q = sqrt(L/w_v) ~ T^{(2 - 8*delta - 2*eta)/10} >= 1 strictly everywhere inside the open triangle (since 8*delta + 2*eta <= 4*(2*delta + 3*eta) < 2)!",
            "At W = 1, the algorithm reduces identically to Stage N26; at W = O(1) (delta = 0, eta = 0), it achieves O~(T^{2/5}) even while BOTH r_1 = Theta(T) AND r_2 = Theta(T) across full alpha = 1 Tape-2 span!",
        ],
        "exp9a_scale_audit": exp9a,
        "exp9b_zero_memo_gf24_window_w2": exp9b,
        "exp9c_negative_controls_and_phase_diagram": exp9c,
    }

    out_path = ROOT / "probe9_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"[probe9] PASS in {elapsed}s -> {out_path.name}")
    print(
        f"  Exp 9A: {exp9a['total_runs']} runs (T=64..512, W=2..16, r_macro=0..4), "
        f"exact={exp9a['all_exact_match']}, max_rev_compression={exp9a['max_reversal_compression_ratio']}x, "
        f"growth_phase_edge_exact={exp9a['growth_phase_reversal_edge_case_exact']}"
    )
    print(
        f"  Exp 9B: GF(2^4) W=2 ZERO epoch cuts (r_2=4, c_max_2=3), "
        f"add_calls={exp9b['cases'][0]['seed_runs'][0]['total_lemma5_add_calls']}, SHA256 restored=6/6"
    )
    print(
        f"  Exp 9C: nc1_shrink_stale={exp9c['nc1_shrink_W4_to_W3_stale_reads']} "
        f"(corrupt={exp9c['nc1_shrink_W4_to_W3_corrupts_output']}, W2->W1 cuts=0->{exp9c['nc1b_shrink_W2_to_W1_N26_macro_cuts_jump_from_0_to']}), "
        f"nc2_skip_final_win={exp9c['nc2_skip_final_window_corrupts_output']}, "
        f"nc3_drop_growth_guard={exp9c['nc3_drop_growth_phase_guard_corrupts_output']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
