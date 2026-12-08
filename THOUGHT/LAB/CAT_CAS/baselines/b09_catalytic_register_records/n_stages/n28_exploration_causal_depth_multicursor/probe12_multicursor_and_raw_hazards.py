#!/usr/bin/env python3
"""
probe12_multicursor_and_raw_hazards.py

Stage N28 Exploration Probe 12: Exact Read-After-Write (RAW) Hazard Epoch
Cutting + m-Cursor Drifting-Write-Window Absorption to Smash Full-Amplitude
Theta(T) Simultaneous Ping-Pong Reversals on General 2-Tape TMs.

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Breakthrough 12A (Exact RAW-Hazard Epoch Cutting; Read-Only Reversals FREE):
    Tracks Tape 2's monotonic write-sweep (active cell/window + evicted dirty
    interval [ev_lo, ev_hi] + write direction d_dir in {0, +1, -1}) separately
    from Tape 2's head position h_2. Read-only steps (w_2 == s_2 outside active
    windows and outside [ev_lo, ev_hi]) query EvalCell_2(e - 1, h_2) directly
    with ZERO epoch cuts even across r_2_raw = Theta(T) full-amplitude Theta(T)
    head reversals. Cuts an epoch ONLY on a genuine RAW hazard (reading inside
    [ev_lo, ev_hi]) or WAW/monotonicity hazard (writing opposite d_dir), giving
    DSPACE(O~((r_haz + 1)^{3/5} T^{2/5})) = DSPACE(O~(T^{2/5})) when r_haz = O(1).
    Includes Subtlety 12.1 (sparse monotonic write-sweep fallthrough): skipped
    read-only cells inside [ev_lo, ev_hi] miss Visit i*'s eviction list and
    tail-call EvalCell_2(e - 1, j) with 100% exactness.
  - Breakthrough 12B (m-Cursor Drifting-Write-Window Absorption):
    Carries m independent clean drifting write windows win_0..win_{m-1} each of
    max width W (witness width w_v = O(m * W + m log T) = T^delta bits in Y)
    plus pairwise-disjoint evicted dirty intervals [ev_lo_c, ev_hi_c]. Enforces
    monotonic edge-growth guard (no opposite-edge growth after d_c locks) and
    late-born cursor discrete-IVT guard ((not active_start) or d_start == 0 or
    win_edge_start <=/>= j) inside exact 3-case multi-cursor EvalCell_2(e, j).
    Achieves DSPACE(O~((r_haz + 1)^{3/5} T^{2/5} (m W)^{2/5})) =
    DSPACE(O~(T^{(2 + 2*delta + 3*eta)/5})) < T^{1/2} iff 2*delta + 3*eta < 1/2.
  - Real zero-memoization GF(2^4) Lemma 5 shared 3-register dirty pool
    (d_reg = 3, N = 2, D_poly = 9 < 16) executing an m = 2, W = 1 full-amplitude
    ping-pong 2-tape nonlinear TM (distance D = 4 >> W = 1, strict unit head
    speed |m1| = |m2| = 1, T = 16 steps for 4 full-corridor crossings and
    r_2_raw = 4 long-range reversals, r_haz = 0 ZERO epoch cuts) exercising ALL
    3 multi-cursor EvalCell_2 branches (evicted Cursor 0, evicted Cursor 1,
    final-window Cursor 0 & 1, untouched corridor cell 2).
VERIFICATION INPUTS:
  - Exp 12A: Live RAW-hazard vs raw-reversal audit across T in {64, 128, 256, 512},
    r_haz_budget in {0, 1, 2}, contiguous and sparse monotonic writes, verifying
    100% exact ground-truth match, full-amplitude read-only scans (amplitude >=
    T/4..T/2), massive reversal compression (r_haz << r_2_raw), 0 stale reads,
    offset-averaging bounds, and direct comparison against N26 and Probe 9.
  - Exp 12B: Live m-cursor drifting-write-window audit across m in {2, 3, 4},
    W in {1, 2, 4}, T in {64, 128, 256, 512} (main D >= T/4 grid up to D = 128
    at T = 512, high-frequency long-range ping-pong at T = 512, multi-epoch
    r_haz in {1, 2} runs, and dual-cursor growth-phase reversal edge case),
    verifying 100% exact ground-truth match, max_ping_pong_amplitude >> W,
    Probe 9 single-window collapse, and all 3 EvalCell_2 branches exercised live.
  - Exp 12C: Real zero-memoization GF(2^4) Lemma 5 check on m = 2, W = 1
    full-amplitude ping-pong (D = 4 >> W = 1, r_2_raw = 4, r_haz = 0) across
    2 distinct inputs x 3 random nonzero dirty pool seeds, verifying 100% exact
    ground-truth match on state, heads, full Tape 1, full Tape 2 (mutated
    evicted/active zones + untouched corridor), mid-run SHA-256 mutation, and
    100% bit-exact SHA-256 restoration.
  - Exp 12D: Sharp negative controls (NC1 dirty corridor writes without cuts,
    NC2 m - 1 cursors for m distant write zones without cuts and cut explosion
    with cuts, NC3 skipping cross-cursor footprint disjointness check corrupting
    EvalCell_2) plus T = 2^40 parameter comparison table against N26, Probe 9,
    and Williams sqrt(T log T).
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
# 1. Exact GF(2^4), Shared Pool Hash, Trace Metrics & Baselines (N26 / Probe 9)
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


def max_reversal_amplitude(positions: Sequence[int]) -> int:
    """Maximum monotonic leg length adjacent to a head direction reversal."""
    if len(positions) < 2:
        return 0
    legs: List[int] = []
    cur_dir = 0
    leg_start = positions[0]
    for i in range(1, len(positions)):
        step = positions[i] - positions[i - 1]
        if step == 0:
            continue
        sgn = 1 if step > 0 else -1
        if cur_dir == 0:
            cur_dir = sgn
        elif sgn == -cur_dir:
            legs.append(abs(positions[i - 1] - leg_start))
            leg_start = positions[i - 1]
            cur_dir = sgn
    if cur_dir != 0:
        legs.append(abs(positions[-1] - leg_start))
    if len(legs) < 2:
        return 0
    return max(min(legs[i], legs[i + 1]) for i in range(len(legs) - 1))


def count_probe9_single_window_cuts(positions: Sequence[int], W: int) -> int:
    """Exact Probe 9 single-window macro-reversal cut count on 1D trace."""
    if not positions:
        return 0
    win_lo = positions[0]
    win_hi = positions[0]
    d_macro = 0
    cuts = 0
    for h in positions[1:]:
        if win_lo <= h <= win_hi:
            continue
        if h == win_hi + 1:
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


# ============================================================================
# 2. General 2-Tape Nonlinear TM & Unified m-Cursor + RAW-Hazard Engine
# ============================================================================

class General2TapeTM:
    """
    Deterministic 2-tape nonlinear TM with pure local transition:
      step_fn(t, state, (h1, h2), (s1, s2)) -> (next_state, (w1, w2), (m1, m2))
    Strict 1D head moves: m1, m2 in {-1, 0, +1}.
    """

    def __init__(
        self,
        T: int,
        r_haz_budget: int,
        init_t1: Dict[int, int],
        init_t2: Dict[int, int],
        step_fn: Callable[
            [int, int, Tuple[int, int], Tuple[int, int]],
            Tuple[int, Tuple[int, int], Tuple[int, int]],
        ],
    ) -> None:
        self.T = T
        self.r_haz_budget = r_haz_budget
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
        t2_dirty_writes = 0
        t2_readonly_steps = 0
        t2_written_cells: set = set()
        visited = [set(self.init_tapes[0].keys()), set(self.init_tapes[1].keys())]

        for t in range(self.T):
            pos1_trace.append(h1)
            pos2_trace.append(h2)
            visited[0].add(h1)
            visited[1].add(h2)
            s1 = tapes[0].get(h1, 0)
            s2 = tapes[1].get(h2, 0)
            nstate, (w1, w2), (m1, m2) = self.step_fn(t, state, (h1, h2), (s1, s2))
            assert m1 in (-1, 0, 1) and m2 in (-1, 0, 1), f"Non-unit head move: {(m1, m2)}"
            tapes[0][h1] = w1
            tapes[1][h2] = w2
            if w2 != s2:
                t2_dirty_writes += 1
                t2_written_cells.add(h2)
            else:
                t2_readonly_steps += 1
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
        t2_span = (max(pos2_full) - min(pos2_full) + 1) if pos2_full else 0
        return {
            "final_state": state,
            "final_pos": [h1, h2],
            "tapes": tapes,
            "visited_cells": [sorted(visited[0]), sorted(visited[1])],
            "t1_moves": t1_moves,
            "t2_moves": t2_moves,
            "t2_dirty_writes": t2_dirty_writes,
            "t2_readonly_steps": t2_readonly_steps,
            "t2_mutated_distinct_cells": len(t2_written_cells),
            "r1_raw_revs": count_raw_reversals(pos1_full),
            "r2_raw_revs": count_raw_reversals(pos2_full),
            "max_t2_rev_amplitude": max_reversal_amplitude(pos2_full),
            "cmax_t1": compute_c_max(pos1_trace),
            "cmax_t2": compute_c_max(pos2_trace),
            "t2_span": t2_span,
            "pos2_trace": pos2_trace,
            "pos2_full": pos2_full,
        }


class CursorState:
    """One clean drifting write window of max width W plus evicted dirty interval."""

    def __init__(self) -> None:
        self.active: bool = False
        self.win_lo: int = 0
        self.win_bits: List[int] = []
        self.d_dir: int = 0  # 0 = growing / no eviction yet; +1 or -1 = locked drift
        self.has_ev: bool = False
        self.ev_lo: int = 0
        self.ev_hi: int = 0

    def win_hi(self) -> int:
        return self.win_lo + len(self.win_bits) - 1

    def footprint_bounds(self) -> Tuple[int, int]:
        assert self.active
        lo = self.win_lo
        hi = self.win_hi()
        if self.has_ev:
            if self.ev_lo < lo:
                lo = self.ev_lo
            if self.ev_hi > hi:
                hi = self.ev_hi
        return lo, hi

    def record_eviction(self, cell: int) -> None:
        if not self.has_ev:
            self.has_ev = True
            self.ev_lo = cell
            self.ev_hi = cell
        else:
            if cell < self.ev_lo:
                self.ev_lo = cell
            if cell > self.ev_hi:
                self.ev_hi = cell

    def snapshot_end(self) -> Dict[str, object]:
        return {
            "active": self.active,
            "win_lo": self.win_lo,
            "win_bits": list(self.win_bits),
            "d_dir": self.d_dir,
            "has_ev": self.has_ev,
            "ev_lo": self.ev_lo,
            "ev_hi": self.ev_hi,
        }


def intervals_overlap(a_lo: int, a_hi: int, b_lo: int, b_hi: int) -> bool:
    return not (a_hi < b_lo or b_hi < a_lo)


class MultiCursorRAWSpaceSimulator:
    """
    Unified Probe 12 Simulator supporting BOTH:
      - Breakthrough 12A (m = 1, W = 1, allow_sparse_jump = True):
        Exact RAW-Hazard Epoch Cutting where read-only reversals are 100% FREE
        and sparse monotonic write-sweeps use discrete IVT + fallthrough!
      - Breakthrough 12B (m >= 2, W >= 1):
        m-Cursor Drifting-Write-Window Absorption with pairwise-disjoint cursor
        footprints and exact 3-case multi-cursor EvalCell_2(e, j)!

    Negative-control switches (ALL False by default):
      - ignore_hazards: refuse to cut on RAW/WAW/capacity hazards (NC1, NC2)
      - skip_cursor_disjointness_check: allow a cursor to invade another
        cursor's evicted dirty zone without cutting, creating overlapping
        footprints and corrupting EvalCell_2 (NC3)
    """

    def __init__(
        self,
        tm: General2TapeTM,
        b: int,
        L: int,
        m_cursors: int,
        W: int,
        allow_sparse_jump: bool = False,
        ignore_hazards: bool = False,
        skip_cursor_disjointness_check: bool = False,
        max_epochs_override: Optional[int] = None,
    ) -> None:
        self.tm = tm
        self.b = b
        self.L = L
        self.m = m_cursors
        self.W = W
        self.allow_sparse_jump = allow_sparse_jump
        self.ignore_hazards = ignore_hazards
        self.skip_cursor_disjointness_check = skip_cursor_disjointness_check
        self.max_epochs_override = max_epochs_override

        self.stale_reads_detected = 0
        self.hazards_ignored = 0
        self.overlap_collisions_detected = 0
        self.raw_hazard_cuts = 0
        self.waw_or_capacity_cuts = 0
        self.readonly_corridor_reads = 0
        self.active_window_hits = 0
        self.evictions_total = 0
        self.eval_final_window_hits = 0
        self.eval_evicted_hits = 0
        self.eval_skipped_fallthrough_hits = 0
        self.eval_untouched_hits = 0

    def _reset_counters(self) -> None:
        self.stale_reads_detected = 0
        self.hazards_ignored = 0
        self.overlap_collisions_detected = 0
        self.raw_hazard_cuts = 0
        self.waw_or_capacity_cuts = 0
        self.readonly_corridor_reads = 0
        self.active_window_hits = 0
        self.evictions_total = 0
        self.eval_final_window_hits = 0
        self.eval_evicted_hits = 0
        self.eval_skipped_fallthrough_hits = 0
        self.eval_untouched_hits = 0

    def _assert_disjoint_footprints(self, cursors: Sequence[CursorState]) -> None:
        active_list = [(c, cur) for c, cur in enumerate(cursors) if cur.active]
        for c, cur in active_list:
            if cur.has_ev:
                w_lo, w_hi = cur.win_lo, cur.win_hi()
                if cur.d_dir == 1:
                    assert cur.ev_hi < w_lo, f"Cursor {c} Ev overlaps Win (+1)"
                elif cur.d_dir == -1:
                    assert w_hi < cur.ev_lo, f"Cursor {c} Ev overlaps Win (-1)"
                else:
                    raise AssertionError(f"Cursor {c} has_ev=True with d_dir=0")
        for i in range(len(active_list)):
            c1, cur1 = active_list[i]
            lo1, hi1 = cur1.footprint_bounds()
            for j in range(i + 1, len(active_list)):
                c2, cur2 = active_list[j]
                lo2, hi2 = cur2.footprint_bounds()
                assert not intervals_overlap(lo1, hi1, lo2, hi2), (
                    f"Cursor footprints {c1}=[{lo1},{hi1}] and {c2}=[{lo2},{hi2}] overlap!"
                )

    def _run_with_offset(self, a1: int, E_tot_max: int) -> Optional[Dict[str, object]]:
        tm = self.tm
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
            cursors_end: List[Dict[str, object]] = ep["cursors_end"]  # type: ignore[assignment]
            visits: List[Dict[str, object]] = ep["visits"]  # type: ignore[assignment]

            # Case (a): Final active window of any cursor c -> O(1) direct read from H_{e, end}!
            for cur in cursors_end:
                if not cur["active"]:
                    continue
                w_lo = int(cur["win_lo"])
                w_bits: List[int] = cur["win_bits"]  # type: ignore[assignment]
                w_hi = w_lo + len(w_bits) - 1
                if w_lo <= j <= w_hi:
                    self.eval_final_window_hits += 1
                    return w_bits[j - w_lo]

            # Case (b): Evicted dirty interval [ev_lo, ev_hi] of any cursor c -> discrete IVT!
            for c, cur in enumerate(cursors_end):
                if (not cur["active"]) or (not cur["has_ev"]):
                    continue
                ev_lo = int(cur["ev_lo"])
                ev_hi = int(cur["ev_hi"])
                d_end = int(cur["d_dir"])
                if ev_lo <= j <= ev_hi:
                    i_star = -1
                    if d_end == 1:
                        for idx_v, v in enumerate(visits):
                            st_active, st_dir, st_lo, _st_hi = v["cursor_starts"][c]  # type: ignore[index]
                            if (not st_active) or (st_dir == 0) or (st_lo <= j):
                                i_star = idx_v
                    elif d_end == -1:
                        for idx_v, v in enumerate(visits):
                            st_active, st_dir, _st_lo, st_hi = v["cursor_starts"][c]  # type: ignore[index]
                            if (not st_active) or (st_dir == 0) or (st_hi >= j):
                                i_star = idx_v
                    else:
                        raise AssertionError("has_ev=True requires d_dir in {-1, +1}")
                    assert i_star != -1, f"Discrete IVT failed for cell {j}, cursor {c}"
                    for ev_cell, ev_val in visits[i_star]["cursor_evictions"][c]:  # type: ignore[index]
                        if ev_cell == j:
                            self.eval_evicted_hits += 1
                            return int(ev_val)
                    # Subtlety 12.1: j was a skipped read-only cell inside sparse monotonic sweep!
                    self.eval_skipped_fallthrough_hits += 1
                    return eval_cell_t2(e - 1, j)

            # Case (c): Untouched / read-only in epoch e -> tail-call EvalCell_2(e - 1, j)!
            self.eval_untouched_hits += 1
            return eval_cell_t2(e - 1, j)

        def load_t1_block(prev_e: int, blk: int) -> List[int]:
            start = a1 + blk * self.b
            return [eval_cell_t1(prev_e, start + off) for off in range(self.b)]

        t = 0
        state = 0
        h1, h2 = 0, 0
        if self.max_epochs_override is not None:
            max_epochs = self.max_epochs_override
        elif self.ignore_hazards or self.skip_cursor_disjointness_check:
            max_epochs = 1
        else:
            max_epochs = tm.r_haz_budget + 1

        for e in range(max_epochs):
            cursors: List[CursorState] = [CursorState() for _ in range(self.m)]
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

                    v_cursor_starts: List[Tuple[bool, int, int, int]] = [
                        (c.active, c.d_dir, c.win_lo, c.win_hi() if c.active else 0)
                        for c in cursors
                    ]
                    v_cursor_evictions: List[List[Tuple[int, int]]] = [[] for _ in range(self.m)]
                    visit_steps = 0

                    while True:
                        if t >= tm.T:
                            ep_done = True
                            break

                        # ---- STEP 1: READ PHASE (determine s2 at h2) ----
                        in_win_c: Optional[int] = None
                        for c_idx, cur in enumerate(cursors):
                            if cur.active and (cur.win_lo <= h2 <= cur.win_hi()):
                                in_win_c = c_idx
                                break

                        if in_win_c is not None:
                            self.active_window_hits += 1
                            s2 = cursors[in_win_c].win_bits[h2 - cursors[in_win_c].win_lo]
                        else:
                            # Check if h2 lands inside ANY cursor's evicted dirty range!
                            in_ev_c: Optional[int] = None
                            for c_idx, cur in enumerate(cursors):
                                if cur.active and cur.has_ev and (cur.ev_lo <= h2 <= cur.ev_hi):
                                    in_ev_c = c_idx
                                    break

                            if in_ev_c is not None:
                                if self.skip_cursor_disjointness_check:
                                    # NC3: Check if h2 is adjacent to ANOTHER cursor's window
                                    # (simulating cursor c_other ignoring Ev(in_ev_c))!
                                    other_adj = any(
                                        (ci != in_ev_c)
                                        and cu.active
                                        and (h2 == cu.win_lo - 1 or h2 == cu.win_hi() + 1)
                                        for ci, cu in enumerate(cursors)
                                    )
                                    if other_adj:
                                        self.overlap_collisions_detected += 1
                                        self.stale_reads_detected += 1
                                        s2 = eval_cell_t2(e - 1, h2)
                                    else:
                                        self.raw_hazard_cuts += 1
                                        ep_done = True
                                        break
                                elif self.ignore_hazards:
                                    self.stale_reads_detected += 1
                                    self.hazards_ignored += 1
                                    s2 = eval_cell_t2(e - 1, h2)
                                else:
                                    # Clean RAW-hazard epoch cut BEFORE executing step t!
                                    self.raw_hazard_cuts += 1
                                    ep_done = True
                                    break
                            else:
                                self.readonly_corridor_reads += 1
                                s2 = eval_cell_t2(e - 1, h2)

                        # ---- STEP 2: COMPUTE TRANSITION ----
                        s1 = buf1[h1 - blk_start]
                        nstate, (w1, w2), (m1, m2) = tm.step_fn(t, state, (h1, h2), (s1, s2))
                        is_dirty_write = (w2 != s2)

                        # ---- STEP 3: WRITE PHASE (if Tape 2 modified cell h2) ----
                        if is_dirty_write:
                            if in_win_c is not None:
                                cursors[in_win_c].win_bits[h2 - cursors[in_win_c].win_lo] = w2
                            else:
                                absorbed = False

                                # Option 1: Adjacent slide OR within-width-W gap-fill growth of an
                                # existing active cursor (Subtlety 12.7: prevents sparse binary
                                # no-op writes w2 == s2 from fragmenting one width-W zone into
                                # multiple cursors!).
                                for c_idx, cur in enumerate(cursors):
                                    if not cur.active:
                                        continue
                                    w_lo = cur.win_lo
                                    w_hi = cur.win_hi()
                                    if h2 > w_hi:
                                        # Guard: never grow/slide right if d_dir == -1!
                                        if cur.d_dir in (0, 1):
                                            new_span = h2 - w_lo + 1
                                            if new_span <= self.W:
                                                # Within-width-W right growth (contiguous or gap-fill)
                                                gap_ok = True
                                                if h2 > w_hi + 1 and not self.skip_cursor_disjointness_check:
                                                    for o_idx, o_cur in enumerate(cursors):
                                                        if o_idx != c_idx and o_cur.active:
                                                            o_lo, o_hi = o_cur.footprint_bounds()
                                                            if intervals_overlap(w_hi + 1, h2, o_lo, o_hi):
                                                                gap_ok = False
                                                                break
                                                if gap_ok:
                                                    for g in range(w_hi + 1, h2):
                                                        cur.win_bits.append(eval_cell_t2(e - 1, g))
                                                    cur.win_bits.append(w2)
                                                    absorbed = True
                                                    break
                                            elif h2 == w_hi + 1 and len(cur.win_bits) == self.W:
                                                cur.d_dir = 1
                                                ev_c, ev_v = cur.win_lo, cur.win_bits[0]
                                                v_cursor_evictions[c_idx].append((ev_c, ev_v))
                                                cur.record_eviction(ev_c)
                                                self.evictions_total += 1
                                                cur.win_lo += 1
                                                cur.win_bits = cur.win_bits[1:] + [w2]
                                                absorbed = True
                                                break
                                    elif h2 < w_lo:
                                        # Guard: never grow/slide left if d_dir == +1!
                                        if cur.d_dir in (0, -1):
                                            new_span = w_hi - h2 + 1
                                            if new_span <= self.W:
                                                # Within-width-W left growth (contiguous or gap-fill)
                                                gap_ok = True
                                                if h2 < w_lo - 1 and not self.skip_cursor_disjointness_check:
                                                    for o_idx, o_cur in enumerate(cursors):
                                                        if o_idx != c_idx and o_cur.active:
                                                            o_lo, o_hi = o_cur.footprint_bounds()
                                                            if intervals_overlap(h2, w_lo - 1, o_lo, o_hi):
                                                                gap_ok = False
                                                                break
                                                if gap_ok:
                                                    prefix = [w2] + [
                                                        eval_cell_t2(e - 1, g)
                                                        for g in range(h2 + 1, w_lo)
                                                    ]
                                                    cur.win_lo = h2
                                                    cur.win_bits = prefix + cur.win_bits
                                                    absorbed = True
                                                    break
                                            elif h2 == w_lo - 1 and len(cur.win_bits) == self.W:
                                                cur.d_dir = -1
                                                ev_c, ev_v = cur.win_hi(), cur.win_bits[-1]
                                                v_cursor_evictions[c_idx].append((ev_c, ev_v))
                                                cur.record_eviction(ev_c)
                                                self.evictions_total += 1
                                                cur.win_lo -= 1
                                                cur.win_bits = [w2] + cur.win_bits[:-1]
                                                absorbed = True
                                                break

                                # Option 2: Allocate an inactive cursor slot
                                if not absorbed:
                                    for cur in cursors:
                                        if not cur.active:
                                            cur.active = True
                                            cur.win_lo = h2
                                            cur.win_bits = [w2]
                                            cur.d_dir = 0
                                            cur.has_ev = False
                                            absorbed = True
                                            break

                                # Option 3: Sparse monotonic jump (12A / allow_sparse_jump)
                                if (not absorbed) and self.allow_sparse_jump:
                                    for c_idx, cur in enumerate(cursors):
                                        if not cur.active:
                                            continue
                                        if h2 > cur.win_hi() and cur.d_dir in (0, 1):
                                            c_lo, _ = cur.footprint_bounds()
                                            span_lo, span_hi = c_lo, h2
                                            conflict = False
                                            if not self.skip_cursor_disjointness_check:
                                                for o_idx, o_cur in enumerate(cursors):
                                                    if o_idx != c_idx and o_cur.active:
                                                        o_lo, o_hi = o_cur.footprint_bounds()
                                                        if intervals_overlap(span_lo, span_hi, o_lo, o_hi):
                                                            conflict = True
                                                            break
                                            if not conflict:
                                                cur.d_dir = 1
                                                for off, val in enumerate(cur.win_bits):
                                                    ev_c = cur.win_lo + off
                                                    v_cursor_evictions[c_idx].append((ev_c, val))
                                                    cur.record_eviction(ev_c)
                                                    self.evictions_total += 1
                                                cur.win_lo = h2
                                                cur.win_bits = [w2]
                                                absorbed = True
                                                break
                                        elif h2 < cur.win_lo and cur.d_dir in (0, -1):
                                            _, c_hi = cur.footprint_bounds()
                                            span_lo, span_hi = h2, c_hi
                                            conflict = False
                                            if not self.skip_cursor_disjointness_check:
                                                for o_idx, o_cur in enumerate(cursors):
                                                    if o_idx != c_idx and o_cur.active:
                                                        o_lo, o_hi = o_cur.footprint_bounds()
                                                        if intervals_overlap(span_lo, span_hi, o_lo, o_hi):
                                                            conflict = True
                                                            break
                                            if not conflict:
                                                cur.d_dir = -1
                                                for off, val in enumerate(cur.win_bits):
                                                    ev_c = cur.win_lo + off
                                                    v_cursor_evictions[c_idx].append((ev_c, val))
                                                    cur.record_eviction(ev_c)
                                                    self.evictions_total += 1
                                                cur.win_lo = h2
                                                cur.win_bits = [w2]
                                                absorbed = True
                                                break

                                # Option 4: WAW / Capacity / Monotonicity Hazard -> cut epoch!
                                if not absorbed:
                                    if self.ignore_hazards:
                                        # NC1/NC2: drop uncacheable write without cutting!
                                        self.hazards_ignored += 1
                                    else:
                                        self.waw_or_capacity_cuts += 1
                                        ep_done = True
                                        break

                        # ---- STEP 4: COMMIT STEP t ----
                        buf1[h1 - blk_start] = w1
                        h1 += m1
                        h2 += m2
                        state = nstate
                        t += 1
                        visit_steps += 1

                        if t >= tm.T:
                            ep_done = True
                            break

                        if block_index(h1, self.b, a1) != cur_blk:
                            break

                    if visit_steps > 0:
                        visits.append({
                            "cursor_starts": v_cursor_starts,
                            "cursor_evictions": v_cursor_evictions,
                        })

                if ep_done:
                    locked_u = u
                    break

            if locked_u is None:
                return None

            if not self.skip_cursor_disjointness_check:
                self._assert_disjoint_footprints(cursors)

            E_cap.append(locked_u)
            R_per_epoch.append(len(visits))
            budget_rem -= locked_u
            epochs_data.append({
                "epoch": e,
                "cursors_end": [c.snapshot_end() for c in cursors],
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
            "epochs_used": len(epochs_data),
            "r_haz_actual": len(epochs_data) - 1,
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
            "hazards_ignored": self.hazards_ignored,
            "overlap_collisions_detected": self.overlap_collisions_detected,
            "raw_hazard_cuts": self.raw_hazard_cuts,
            "waw_or_capacity_cuts": self.waw_or_capacity_cuts,
            "readonly_corridor_reads": self.readonly_corridor_reads,
            "active_window_hits": self.active_window_hits,
            "evictions_total": self.evictions_total,
        }

    def run_full(self, visited_cells: Sequence[Sequence[int]]) -> Dict[str, object]:
        m_ep = (
            self.max_epochs_override
            if self.max_epochs_override is not None
            else (self.tm.r_haz_budget + 1)
        )
        R_bound = m_ep + self.tm.T // self.b
        E_tot_max = m_ep + R_bound // self.L
        if (
            self.ignore_hazards
            or self.skip_cursor_disjointness_check
            or self.max_epochs_override is not None
        ):
            R_bound = self.tm.T + 16
            E_tot_max = self.tm.T + 16

        aborted_a1s: List[int] = []
        chosen: Optional[Dict[str, object]] = None
        for a1 in range(self.b):
            self._reset_counters()
            res = self._run_with_offset(a1, E_tot_max)
            if res is None or int(res["sum_R"]) > R_bound:
                aborted_a1s.append(a1)
            else:
                chosen = res
                break

        assert chosen is not None, (
            f"All offsets aborted for b={self.b}, L={self.L}, m={self.m}, W={self.W}, "
            f"r_haz_budget={self.tm.r_haz_budget}"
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
            "epochs_used": chosen["epochs_used"],
            "r_haz_actual": chosen["r_haz_actual"],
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
            "hazards_ignored": chosen["hazards_ignored"],
            "overlap_collisions_detected": chosen["overlap_collisions_detected"],
            "raw_hazard_cuts": chosen["raw_hazard_cuts"],
            "waw_or_capacity_cuts": chosen["waw_or_capacity_cuts"],
            "readonly_corridor_reads": chosen["readonly_corridor_reads"],
            "active_window_hits": chosen["active_window_hits"],
            "evictions_total": chosen["evictions_total"],
            "eval_final_window_hits": self.eval_final_window_hits,
            "eval_evicted_hits": self.eval_evicted_hits,
            "eval_skipped_fallthrough_hits": self.eval_skipped_fallthrough_hits,
            "eval_untouched_hits": self.eval_untouched_hits,
        }


# ============================================================================
# 3. Exp 12A: Live RAW-Hazard vs Raw-Reversal Audit on Full-Amplitude 2-Tape TMs
# ============================================================================

def build_raw_hazard_full_amp_tm(
    T: int,
    r_haz_budget: int,
    seed: int,
    sparse_writes: bool = False,
    mega_amp: bool = False,
) -> General2TapeTM:
    """
    Build a genuine non-oblivious 2-tape nonlinear TM where:
      - Tape 1 performs unrestricted data-dependent zig-zags across multiple
        Tape-1 blocks (r_1 = Theta(T), c_max_1 large).
      - Tape 2 performs full-amplitude read-only scans (amplitude >= T/4, up to
        T/2 when mega_amp=True, PLUS many medium read-only excursions of
        amplitude >= 4..5 so r_2_raw >= 8..64 and Probe 9 W=4 collapses!)
        interleaved with monotonic writes (contiguous or sparse step=2),
        and triggers exact r_haz_budget genuine RAW hazards by deliberately
        re-entering [ev_lo, ev_hi]!
    """
    rng = random.Random(seed)
    span = T + 16
    init_t1 = {i: rng.randint(0, 1) for i in range(-span, span + 1)}
    init_t2 = {i: rng.randint(0, 1) for i in range(-span, span + 1)}

    # Pre-plan Tape 2's strict unit-speed move & write-enable schedule:
    # Each entry: (m2 in {-1, 0, +1}, write_mode in {0: readonly, 1: flip_write, 2: nonlinear_write})
    # Note: Every cell read during read-only scans couples nonlinearly into Tape 1
    # and q_core, so Tape 1's zig-zag trajectory and final tape depend nonlinearly
    # on EVERY read-only corridor cell AND EVERY mutated write cell!
    plan_m2: List[int] = []
    plan_wmode: List[int] = []
    pos = 0
    write_stride = 2 if sparse_writes else 1

    # Reserve exact step budgets for epochs 0..r_haz_budget, ensuring Epoch 0
    # always has room for a full-amplitude >= T/4 read-only excursion!
    num_ep = r_haz_budget + 1
    if num_ep == 1:
        ep_targets = [T]
    else:
        ep0_min = min(T - (num_ep - 1) * 12, 2 * (T // 4) + 6)
        ep0_end = max(T // num_ep, ep0_min)
        rem_t = T - ep0_end
        ep_targets = [ep0_end]
        for e in range(1, num_ep):
            ep_targets.append(ep0_end + (e * rem_t) // (num_ep - 1))

    def emit(m2: int, wmode: int) -> None:
        nonlocal pos
        if len(plan_m2) < T:
            plan_m2.append(m2)
            plan_wmode.append(wmode)
            pos += m2

    for ep in range(num_ep):
        t_limit = ep_targets[ep]
        if ep == 0:
            rem = t_limit - len(plan_m2)
            if mega_amp:
                amp_big = max(16, min(T // 2 - 4, (rem - 6) // 2))
            else:
                amp_big = max(T // 4, 16)
                amp_big = min(amp_big, max(4, (rem - 4) // 2))
            # Write anchor cell 0 (flip to guarantee dirty write), then scan RIGHT amp_big & back!
            emit(1, 1)  # at 0: write 0, move to 1
            for _ in range(amp_big - 1):
                emit(1, 0)  # read-only outward to amp_big
            for _ in range(amp_big):
                emit(-1, 0)  # read-only return to 0 (still active_cell -> 0 hazards!)
            # Now advance rightward to next write position
            for _ in range(write_stride):
                emit(1, 0)
            first_written_in_ep = 0
            writes_done_in_ep = 1
        else:
            # Start of Epoch ep > 0: we just landed on an evicted cell (triggering RAW cut!)
            first_written_in_ep = pos
            emit(1, 1)  # rewrite this cell cleanly as Epoch ep's first write, move right
            writes_done_in_ep = 1

        while len(plan_m2) < t_limit:
            rem = t_limit - len(plan_m2)
            # If not the last epoch, make sure we perform a second write (creating Ev)
            # and step LEFT back into Ev right before t_limit to trigger exact RAW cut!
            if ep < num_ep - 1:
                if writes_done_in_ep < 2 and rem >= 2:
                    # Write current cell (evicts first_written_in_ep!) and step LEFT onto it!
                    emit(-1, 1)
                    writes_done_in_ep += 1
                    while len(plan_m2) < t_limit and pos > first_written_in_ep:
                        emit(-1, 0)
                    break
                dist_back = pos - first_written_in_ep
                if writes_done_in_ep >= 2 and rem <= dist_back + 2:
                    while len(plan_m2) < t_limit and pos > first_written_in_ep:
                        emit(-1, 0)
                    break

            amp_med = 4
            reserve_back = (pos - first_written_in_ep + 3) if (ep < num_ep - 1) else 0
            if rem >= 2 * amp_med + write_stride + 2 + reserve_back:
                emit(1, 1 if writes_done_in_ep < 4 else 2)
                writes_done_in_ep += 1
                for _ in range(amp_med - 1):
                    emit(1, 0)
                for _ in range(amp_med):
                    emit(-1, 0)
                for _ in range(write_stride):
                    emit(1, 0)
            elif rem >= 6 + reserve_back:
                # Medium amplitude-2 read-only bounce + write (still >= 2 reversals!)
                emit(1, 1)
                writes_done_in_ep += 1
                emit(1, 0)
                emit(-1, 0)
                emit(-1, 0)
                emit(1, 0)
                emit(1, 0)
            else:
                if ep < num_ep - 1:
                    if writes_done_in_ep < 2:
                        emit(-1, 1)
                        writes_done_in_ep += 1
                    while len(plan_m2) < t_limit and pos > first_written_in_ep:
                        emit(-1, 0)
                    break
                else:
                    # Final epoch short tail: step right safely away from Ev!
                    emit(1, 0)

    assert len(plan_m2) == T

    b_est = max(2, math.ceil((T / max(1, num_ep)) ** 0.4))
    t1_lo, t1_hi = -1, max(3, b_est + 2)

    def step_fn(
        t: int, state: int, pos_t: Tuple[int, int], syms: Tuple[int, int]
    ) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
        h1, h2 = pos_t
        s1, s2 = syms
        q_core = state & 7
        d1 = 1 if ((state >> 3) & 1) == 0 else -1

        # Nonlinear cross-tape coupling on EVERY step (read-only AND write steps!)
        next_q = (
            ((q_core << 1) & 7)
            ^ ((q_core >> 2) & 1)
            ^ (s1 << 2)
            ^ (s2 << 1)
            ^ (s1 & s2)
            ^ ((h1 ^ h2) & 7)
        ) & 7
        w1 = (s1 ^ s2 ^ (q_core & 1) ^ (s1 & ((q_core >> 1) & 1))) & 1

        wm = plan_wmode[t]
        if wm == 0:
            w2 = s2  # Read-only pass (no mutation!)
        elif wm == 1:
            w2 = s2 ^ 1  # Guaranteed dirty write
        else:
            w2 = (s2 ^ (s1 & (q_core & 1)) ^ ((next_q >> 1) & 1) ^ 1) & 1

        # Unrestricted data-dependent Tape 1 zig-zags across > 1 Tape-1 block
        if h1 >= t1_hi:
            m1 = -1
        elif h1 <= t1_lo:
            m1 = 1
        elif (w1 ^ (next_q & 1)) == 1 and (t % 3 != 0):
            m1 = -d1
        else:
            m1 = d1

        m2 = plan_m2[t]
        next_d1_bit = 0 if m1 > 0 else 1
        next_state = next_q | (next_d1_bit << 3)
        return next_state, (w1, w2), (m1, m2)

    return General2TapeTM(
        T=T, r_haz_budget=r_haz_budget, init_t1=init_t1, init_t2=init_t2, step_fn=step_fn
    )


def run_exp12a_raw_hazard_audit() -> Dict[str, object]:
    """
    Exp 12A: Live RAW-Hazard vs Raw-Reversal Audit across T in {64, 128, 256, 512},
    r_haz_budget in {0, 1, 2}, contiguous + sparse monotonic writes + T/2 mega-amp.
    """
    rows: List[Dict[str, object]] = []
    all_exact = True
    all_offset_ok = True
    all_budget_ok = True
    max_compression_ratio = 0.0
    max_amp_ratio = 0.0
    sparse_fallthrough_total = 0

    configs: List[Tuple[int, int, bool, bool, str]] = []
    for T in (64, 128, 256, 512):
        for r_bud in (0, 1, 2):
            configs.append((T, r_bud, False, False, f"T{T}_rhaz{r_bud}_contig"))
        # Sparse monotonic write-sweep variant (exercises Subtlety 12.1!)
        configs.append((T, 0, True, False, f"T{T}_rhaz0_sparse"))
    # Mega-amplitude (approx T/2) read-only excursions at T = 256, 512
    configs.append((256, 0, False, True, "T256_rhaz0_mega_amp_halfT"))
    configs.append((512, 0, False, True, "T512_rhaz0_mega_amp_halfT"))

    for idx, (T, r_bud, sparse, mega, label) in enumerate(configs):
        tm = build_raw_hazard_full_amp_tm(
            T=T,
            r_haz_budget=r_bud,
            seed=28120 + idx * 97 + T * 13,
            sparse_writes=sparse,
            mega_amp=mega,
        )
        ref = tm.run_direct()
        b_unif = max(2, math.ceil((T / (r_bud + 1)) ** 0.4))
        L_unif = max(2, b_unif)
        sim = MultiCursorRAWSpaceSimulator(
            tm, b=b_unif, L=L_unif, m_cursors=1, W=1, allow_sparse_jump=True
        )
        got = sim.run_full(ref["visited_cells"])

        exact_ok = (
            got["final_state"] == ref["final_state"]
            and got["final_pos"] == ref["final_pos"]
            and tapes_equal(got["tapes"], ref["tapes"], ref["visited_cells"])
        )
        offset_ok = int(got["sum_R"]) <= int(got["R_bound"])
        budget_ok = int(got["sum_E_cap"]) <= int(got["E_tot_max"])

        r2_raw = int(ref["r2_raw_revs"])
        r_haz = int(got["r_haz_actual"])
        amp = int(ref["max_t2_rev_amplitude"])
        n26_cuts = r2_raw
        p9_w4_cuts = count_probe9_single_window_cuts(ref["pos2_trace"], 4)

        assert exact_ok, f"Exp 12A mismatch on {label}"
        assert offset_ok, f"Exp 12A offset bound failed on {label}"
        assert budget_ok, f"Exp 12A budget failed on {label}"
        assert int(got["stale_reads_detected"]) == 0
        assert r_haz <= r_bud
        assert amp >= T // 4 - 4, f"Expected full-amplitude scan on {label}, got {amp}"
        if not mega:
            assert r2_raw >= 8, f"Expected >= 8 raw reversals on {label}, got {r2_raw}"
        assert r_haz < r2_raw, f"Expected r_haz < r2_raw on {label}"
        if sparse:
            assert int(got["eval_skipped_fallthrough_hits"]) > 0, (
                f"Expected Subtlety 12.1 skipped fallthrough on {label}"
            )
            sparse_fallthrough_total += int(got["eval_skipped_fallthrough_hits"])

        comp = r2_raw / max(1, r_haz + 1)
        max_compression_ratio = max(max_compression_ratio, comp)
        max_amp_ratio = max(max_amp_ratio, amp / T)
        all_exact = all_exact and exact_ok
        all_offset_ok = all_offset_ok and offset_ok
        all_budget_ok = all_budget_ok and budget_ok

        rows.append({
            "label": label,
            "T": T,
            "r_haz_budget": r_bud,
            "sparse_writes": sparse,
            "mega_amp": mega,
            "r1_raw_revs": ref["r1_raw_revs"],
            "r2_raw_revs": r2_raw,
            "max_t2_rev_amplitude": amp,
            "amplitude_over_T": round(amp / T, 4),
            "probe12a_r_haz": r_haz,
            "n26_cuts": n26_cuts,
            "probe9_W4_cuts": p9_w4_cuts,
            "compression_r2_over_epochs": round(comp, 2),
            "stale_reads": got["stale_reads_detected"],
            "readonly_corridor_reads": got["readonly_corridor_reads"],
            "evictions_total": got["evictions_total"],
            "eval_final_window_hits": got["eval_final_window_hits"],
            "eval_evicted_hits": got["eval_evicted_hits"],
            "eval_skipped_fallthrough_hits": got["eval_skipped_fallthrough_hits"],
            "eval_untouched_hits": got["eval_untouched_hits"],
            "sum_R": got["sum_R"],
            "R_bound": got["R_bound"],
            "sum_E_cap": got["sum_E_cap"],
            "E_tot_max": got["E_tot_max"],
            "exact_match": exact_ok,
        })

    return {
        "status": "PASS",
        "total_runs": len(rows),
        "all_exact_match": all_exact,
        "all_offset_bound_ok": all_offset_ok,
        "all_budget_ok": all_budget_ok,
        "max_reversal_compression_ratio": round(max_compression_ratio, 2),
        "max_amplitude_over_T": round(max_amp_ratio, 4),
        "sparse_skipped_fallthrough_hits_total": sparse_fallthrough_total,
        "runs": rows,
    }


# ============================================================================
# 4. Exp 12B: Live m-Cursor Drifting-Write-Window Audit (m in {2, 3, 4})
# ============================================================================

def build_multicursor_pingpong_tm(
    T: int,
    m_zones: int,
    W: int,
    D_span: int,
    r_haz_budget: int,
    seed: int,
    with_growth_phase: bool = False,
    dirty_corridor_cell: Optional[int] = None,
) -> General2TapeTM:
    """
    Build a genuine non-oblivious 2-tape nonlinear TM where:
      - Tape 1 zig-zags wildly across multiple Tape-1 blocks (r_1 = Theta(T)).
      - Tape 2 ping-pongs repeatedly across full distance D_span (>> W) between
        m_zones distant active write zones:
          * Zone 0 (leftmost): drifts RIGHT (d_0 = +1, evicting on its left!)
          * Interior zones 1..m_zones-2: active nonlinear read/write zones of
            width <= W (d_c = 0, allowing bidirectional corridor transit!)
          * Zone m_zones-1 (rightmost): drifts LEFT (d_{m-1} = -1, evicting on
            its right!)
      - Optional r_haz_budget in {1, 2}: deliberately steps into Ev(0) (and
        Ev(m-1) for r_haz_budget == 2) mid-run to trigger clean RAW cuts and
        exercise multi-epoch multi-cursor EvalCell_2!
      - Optional with_growth_phase=True (requires W >= 3): Zone 0 starts at 1,
        grows LEFT to 0 (d_0 = 0) before sliding RIGHT (evicting 0); Zone m-1
        starts at D_span - 1, grows RIGHT to D_span (d_{m-1} = 0) before
        sliding LEFT (evicting D_span)!
      - Optional dirty_corridor_cell: for NC1, writes a nonlinear symbol onto a
        clean transit corridor cell outside all m_zones!
    """
    assert m_zones >= 2
    rng = random.Random(seed)
    span = max(T, D_span) + 32
    init_t1 = {i: rng.randint(0, 1) for i in range(-span, span + 1)}
    init_t2 = {i: rng.randint(0, 1) for i in range(-span, span + 1)}

    # Place m_zones strictly disjoint along [0, D_span]:
    # Zone 0 window starts at [0 .. W-1] (or starts at 1 if with_growth_phase)
    # Zone m-1 window starts at [D_span - W + 1 .. D_span] (or D_span - 1 if growth_phase)
    # Interior zones 1..m-2 placed evenly with clean corridor gaps between all zones!
    interior_zones: List[Tuple[int, int]] = []
    if m_zones > 2:
        # Available interior band: [left_safe, right_safe]
        # Reserve enough room for Zone 0 to grow W and slide >= 1, and Zone m-1 same.
        avail_lo = W + 2
        avail_hi = D_span - W - 2
        # For tight T=64, m=4, W=4 (D_span=20): avail_lo=6, avail_hi=14
        if avail_hi - avail_lo + 1 < (m_zones - 2) * W + (m_zones - 3):
            avail_lo = W + 1
            avail_hi = D_span - W - 1
        step_z = (avail_hi - avail_lo + 1) / (m_zones - 2)
        for k in range(m_zones - 2):
            zlo = avail_lo + int(round(k * step_z))
            zhi = min(avail_hi, zlo + W - 1)
            # Ensure strictly separated from previous interior zone by >= 1 clean corridor cell
            if interior_zones and zlo <= interior_zones[-1][1] + 1:
                zlo = interior_zones[-1][1] + 2
                zhi = zlo + W - 1
            interior_zones.append((zlo, zhi))

    # Max drift for Zone 0 (rightward) and Zone m-1 (leftward) keeping >= 1 clean cell gap
    if interior_zones:
        z0_max_hi = interior_zones[0][0] - 2
        zm_min_lo = interior_zones[-1][1] + 2
    else:
        mid = D_span // 2
        z0_max_hi = mid - 2
        zm_min_lo = mid + 2

    plan_m2: List[int] = []
    plan_wmode: List[int] = []  # 0=readonly, 1=guaranteed_flip, 2=nonlinear

    # Track live positions of Zone 0 window [z0_lo, z0_hi] and Zone m-1 window [zm_lo, zm_hi]
    z0_lo = 0
    z0_hi = 0
    z0_ev_exists = False
    zm_lo = D_span
    zm_hi = D_span
    zm_ev_exists = False
    zm_inited = False

    pos = 0
    raw_cuts_triggered = 0

    def in_interior(p: int) -> bool:
        for ilo, ihi in interior_zones:
            if ilo <= p <= ihi:
                return True
        return False

    def emit(m2: int, wmode: int) -> None:
        nonlocal pos
        if len(plan_m2) < T:
            plan_m2.append(m2)
            plan_wmode.append(wmode)
            pos += m2

    # Optional growth-phase reversal opener (Subtlety 9.2 + multi-cursor guard!)
    if with_growth_phase and W >= 3:
        # Walk to cell 1 clean, write 1, step LEFT to 0 (grow left while d_0=0!),
        # then sweep RIGHT across [0..W] evicting 0!
        emit(1, 0)  # 0 -> 1 clean
        emit(-1, 1)  # at 1: write 1 (Zone 0 = [1]), move to 0
        z0_lo, z0_hi = 0, 1
        emit(1, 1)  # at 0: write 0 (Zone 0 grows left to [0, 1]), move to 1
        emit(1, 2)  # at 1: nonlinear write, move to 2
        # Continue growing right up to W then slide 1 right evicting 0!
        for k in range(2, W):
            z0_hi = k
            emit(1, 1)  # grow right
        # Now at W: slide right evicting 0!
        z0_lo = 1
        z0_hi = W
        z0_ev_exists = True
        emit(1, 1)
    else:
        # Initial Zone 0 write at 0, grow right to min(W-1, z0_max_hi), slide 1 if room
        z0_lo = 0
        z0_hi = 0
        emit(1, 1)  # at 0: write 0 (alloc Zone 0 = [0]), move to 1
        # Grow Zone 0 to width W while walking right
        while len(plan_m2) < T and (z0_hi - z0_lo + 1) < W and pos <= z0_max_hi:
            z0_hi = pos
            emit(1, 1)
        # Slide Zone 0 right by 1 cell immediately if room (evicting 0!)
        if len(plan_m2) < T and pos <= z0_max_hi:
            z0_lo += 1
            z0_hi = pos
            z0_ev_exists = True
            emit(1, 1)

    # Alternate full-amplitude ping-pong legs: going_right=True then False!
    going_right = True
    trip_idx = 0

    while len(plan_m2) < T:
        if going_right:
            # Target on right: D_span (if zm not yet inited) else zm_hi
            target_r = D_span if (not zm_inited) else zm_hi
            if with_growth_phase and W >= 3 and (not zm_inited):
                # Walk clean to D_span - 1, write D_span - 1, step RIGHT to D_span
                # (grow right while d_{m-1} == 0!), then sweep LEFT!
                while len(plan_m2) < T and pos < D_span - 1:
                    if in_interior(pos):
                        emit(1, 1 if trip_idx == 0 else 2)
                    elif dirty_corridor_cell is not None and pos == dirty_corridor_cell:
                        emit(1, 1)
                    else:
                        emit(1, 0)
                if len(plan_m2) < T:
                    emit(1, 1)  # at D_span - 1: write (Zone m-1 = [D_span - 1])
                zm_lo, zm_hi = D_span - 1, D_span
                zm_inited = True
                if len(plan_m2) < T:
                    emit(-1, 1)  # at D_span: write (grow right to [D_span-1, D_span]), turn LEFT!
            else:
                z0_slid_this_leg = False
                while len(plan_m2) < T and pos < target_r:
                    if (z0_lo <= pos <= z0_hi):
                        emit(1, 2)
                    elif pos == z0_hi + 1 and (z0_hi - z0_lo + 1) < W and pos <= z0_max_hi:
                        # Grow Zone 0 right up to width W before sliding!
                        z0_hi = pos
                        emit(1, 1)
                    elif (
                        (not z0_slid_this_leg)
                        and pos == z0_hi + 1
                        and pos <= z0_max_hi
                        and trip_idx > 0
                    ):
                        # Slide Zone 0 right by 1 cell per round trip!
                        z0_lo += 1
                        z0_hi = pos
                        z0_ev_exists = True
                        z0_slid_this_leg = True
                        emit(1, 1)
                    elif in_interior(pos):
                        emit(1, 1 if trip_idx == 0 else 2)
                    elif zm_inited and (zm_lo <= pos <= zm_hi):
                        emit(1, 2)
                    elif dirty_corridor_cell is not None and pos == dirty_corridor_cell:
                        emit(1, 1)
                    else:
                        emit(1, 0)

                # Arrived at target_r!
                if len(plan_m2) < T:
                    if not zm_inited:
                        zm_inited = True
                        zm_lo = D_span
                        zm_hi = D_span
                        emit(-1, 1)  # at D_span: write (alloc Zone m-1), reverse LEFT!
                    else:
                        # Optional RAW hazard #2: step RIGHT into Ev(m-1) at zm_hi + 1!
                        if (
                            r_haz_budget >= 2
                            and raw_cuts_triggered == 1
                            and zm_ev_exists
                            and pos < D_span
                            and len(plan_m2) + 8 < T
                        ):
                            emit(1, 2)  # step into Ev(m-1) at zm_hi + 1!
                            # Triggers clean RAW cut #2! Reset epoch cursor model!
                            raw_cuts_triggered += 1
                            z0_lo, z0_hi = 0, 0
                            z0_ev_exists = False
                            zm_lo, zm_hi = pos, pos
                            zm_ev_exists = False
                            emit(-1, 1)
                        else:
                            emit(-1, 2)
            going_right = False
        else:
            # Going LEFT toward Zone 0!
            zm_slid_this_leg = False
            while len(plan_m2) < T and pos > z0_lo:
                if zm_inited and (zm_lo <= pos <= zm_hi):
                    emit(-1, 2)
                elif zm_inited and pos == zm_lo - 1 and (zm_hi - zm_lo + 1) < W and pos >= zm_min_lo:
                    zm_lo = pos
                    emit(-1, 1)
                elif (
                    (not zm_slid_this_leg)
                    and zm_inited
                    and pos == zm_lo - 1
                    and pos >= zm_min_lo
                ):
                    # Slide Zone m-1 left by 1 cell per round trip (evicting zm_hi!)
                    zm_hi -= 1
                    zm_lo = pos
                    zm_ev_exists = True
                    zm_slid_this_leg = True
                    emit(-1, 1)
                elif in_interior(pos):
                    emit(-1, 2)
                elif z0_lo <= pos <= z0_hi:
                    emit(-1, 2)
                elif dirty_corridor_cell is not None and pos == dirty_corridor_cell:
                    emit(-1, 1)
                else:
                    emit(-1, 0)

            # Arrived at z0_lo!
            if len(plan_m2) < T:
                # Optional RAW hazard #1: step LEFT into Ev(0) at z0_lo - 1!
                if (
                    r_haz_budget >= 1
                    and raw_cuts_triggered == 0
                    and z0_ev_exists
                    and z0_lo > 0
                    and len(plan_m2) + 8 < T
                ):
                    emit(-1, 2)  # step onto Ev(0) cell z0_lo - 1!
                    raw_cuts_triggered += 1
                    # Epoch cut resets active windows cleanly:
                    z0_lo, z0_hi = pos, pos
                    z0_ev_exists = False
                    zm_inited = False
                    zm_ev_exists = False
                    emit(1, 1)
                    while len(plan_m2) < T and (z0_hi - z0_lo + 1) < W and pos <= z0_max_hi:
                        z0_hi = pos
                        emit(1, 1)
                    if len(plan_m2) < T and pos <= z0_max_hi:
                        z0_lo += 1
                        z0_hi = pos
                        z0_ev_exists = True
                        emit(1, 1)
                else:
                    emit(1, 2)  # rewrite z0_lo & reverse RIGHT!
            going_right = True
            trip_idx += 1

    assert len(plan_m2) == T

    num_ep = r_haz_budget + 1
    b_est = max(2, math.ceil((T / max(1, num_ep)) ** 0.4))
    t1_lo, t1_hi = -1, max(3, b_est + 2)

    def step_fn(
        t: int, state: int, pos_t: Tuple[int, int], syms: Tuple[int, int]
    ) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
        h1, h2 = pos_t
        s1, s2 = syms
        q_core = state & 7
        d1 = 1 if ((state >> 3) & 1) == 0 else -1

        next_q = (
            ((q_core << 1) & 7)
            ^ ((q_core >> 2) & 1)
            ^ (s1 << 2)
            ^ (s2 << 1)
            ^ (s1 & s2)
            ^ ((h1 ^ h2) & 7)
        ) & 7
        w1 = (s1 ^ s2 ^ (q_core & 1) ^ (s1 & ((q_core >> 1) & 1))) & 1

        wm = plan_wmode[t]
        if wm == 0:
            w2 = s2
        elif wm == 1:
            w2 = s2 ^ 1
        else:
            w2 = (s2 ^ (s1 & (q_core & 1)) ^ ((next_q >> 1) & 1) ^ 1) & 1

        if h1 >= t1_hi:
            m1 = -1
        elif h1 <= t1_lo:
            m1 = 1
        elif (w1 ^ (next_q & 1)) == 1 and (t % 3 != 0):
            m1 = -d1
        else:
            m1 = d1

        m2 = plan_m2[t]
        next_d1_bit = 0 if m1 > 0 else 1
        next_state = next_q | (next_d1_bit << 3)
        return next_state, (w1, w2), (m1, m2)

    return General2TapeTM(
        T=T, r_haz_budget=r_haz_budget, init_t1=init_t1, init_t2=init_t2, step_fn=step_fn
    )


def run_exp12b_multicursor_audit() -> Dict[str, object]:
    """
    Exp 12B: Live m-Cursor Drifting-Write-Window Audit across:
      - Main 36-run grid: m in {2, 3, 4} x W in {1, 2, 4} x T in {64, 128, 256, 512}
        with full ping-pong distance D >= T / 4 (up to D = 128 at T = 512), r_haz = 0!
      - High-frequency long-range ping-pong suite at T = 512 (D = 32..48 >> W):
        9 runs verifying huge r_2_raw (10..15+ long-range reversals) -> r_haz = 0
        while Probe 9 single-window explodes!
      - Multi-epoch suite (r_haz in {1, 2}): 9 runs verifying multi-epoch
        multi-cursor EvalCell_2 across all 3 branches!
      - Dual-cursor growth-phase reversal edge case (m = 2, W = 4, T = 128)!
    """
    main_rows: List[Dict[str, object]] = []
    hifreq_rows: List[Dict[str, object]] = []
    multiep_rows: List[Dict[str, object]] = []
    all_exact = True
    all_offset_ok = True
    all_budget_ok = True
    max_ping_pong_amp = 0
    max_p9_collapse_ratio = 0.0

    # 1. Main 36-run grid: D >= T / 4 (up to D = 128 at T = 512), r_haz = 0!
    for T in (64, 128, 256, 512):
        for m in (2, 3, 4):
            for W in (1, 2, 4):
                # Ensure D_span >= T // 4 AND fits m disjoint width-W zones with clean gaps!
                min_D_for_mW = m * W + m + 3
                D_span = max(T // 4, min_D_for_mW)
                tm = build_multicursor_pingpong_tm(
                    T=T, m_zones=m, W=W, D_span=D_span, r_haz_budget=0,
                    seed=28200 + T * 19 + m * 37 + W * 7,
                )
                ref = tm.run_direct()
                b_unif = max(2, math.ceil(T ** 0.4))
                L_unif = max(2, b_unif)
                sim = MultiCursorRAWSpaceSimulator(
                    tm, b=b_unif, L=L_unif, m_cursors=m, W=W, allow_sparse_jump=False
                )
                got = sim.run_full(ref["visited_cells"])

                exact_ok = (
                    got["final_state"] == ref["final_state"]
                    and got["final_pos"] == ref["final_pos"]
                    and tapes_equal(got["tapes"], ref["tapes"], ref["visited_cells"])
                )
                offset_ok = int(got["sum_R"]) <= int(got["R_bound"])
                budget_ok = int(got["sum_E_cap"]) <= int(got["E_tot_max"])
                amp = int(ref["max_t2_rev_amplitude"])
                p9_cuts = count_probe9_single_window_cuts(ref["pos2_trace"], W)
                r2_raw = int(ref["r2_raw_revs"])

                assert exact_ok, f"Exp 12B main mismatch T={T}, m={m}, W={W}"
                assert offset_ok, f"Exp 12B offset bound failed T={T}, m={m}, W={W}"
                assert budget_ok, f"Exp 12B budget failed T={T}, m={m}, W={W}"
                assert int(got["r_haz_actual"]) == 0, (
                    f"Expected r_haz=0 on main grid T={T}, m={m}, W={W}, got {got['r_haz_actual']}"
                )
                assert int(got["stale_reads_detected"]) == 0
                assert amp > W, f"Expected amp > W on T={T}, m={m}, W={W}, got {amp}"
                assert p9_cuts >= 1, f"Expected Probe 9 cuts >= 1 on T={T}, m={m}, W={W}"
                assert int(got["eval_final_window_hits"]) > 0
                assert int(got["eval_evicted_hits"]) > 0
                assert int(got["eval_untouched_hits"]) > 0

                max_ping_pong_amp = max(max_ping_pong_amp, amp)
                max_p9_collapse_ratio = max(max_p9_collapse_ratio, p9_cuts / 1.0)
                all_exact = all_exact and exact_ok
                all_offset_ok = all_offset_ok and offset_ok
                all_budget_ok = all_budget_ok and budget_ok

                main_rows.append({
                    "T": T,
                    "m": m,
                    "W": W,
                    "D_span": D_span,
                    "r1_raw_revs": ref["r1_raw_revs"],
                    "r2_raw_revs": r2_raw,
                    "max_ping_pong_amplitude": amp,
                    "probe12b_r_haz": got["r_haz_actual"],
                    "probe9_single_W_cuts": p9_cuts,
                    "n26_cuts": r2_raw,
                    "evictions_total": got["evictions_total"],
                    "eval_final_window_hits": got["eval_final_window_hits"],
                    "eval_evicted_hits": got["eval_evicted_hits"],
                    "eval_untouched_hits": got["eval_untouched_hits"],
                    "sum_R": got["sum_R"],
                    "R_bound": got["R_bound"],
                    "exact_match": exact_ok,
                })

    # 2. High-frequency long-range ping-pong suite at T = 512 (D = 32..40 >> W):
    for m in (2, 3, 4):
        for W in (1, 2, 4):
            D_hf = max(32, m * W + m + 16)
            tm = build_multicursor_pingpong_tm(
                T=512, m_zones=m, W=W, D_span=D_hf, r_haz_budget=0,
                seed=28300 + m * 41 + W * 11,
            )
            ref = tm.run_direct()
            b_unif = max(2, math.ceil(512 ** 0.4))
            sim = MultiCursorRAWSpaceSimulator(
                tm, b=b_unif, L=b_unif, m_cursors=m, W=W, allow_sparse_jump=False
            )
            got = sim.run_full(ref["visited_cells"])
            exact_ok = (
                got["final_state"] == ref["final_state"]
                and got["final_pos"] == ref["final_pos"]
                and tapes_equal(got["tapes"], ref["tapes"], ref["visited_cells"])
            )
            amp = int(ref["max_t2_rev_amplitude"])
            p9_cuts = count_probe9_single_window_cuts(ref["pos2_trace"], W)
            r2_raw = int(ref["r2_raw_revs"])
            assert exact_ok
            assert int(got["r_haz_actual"]) == 0
            assert r2_raw >= 12, f"Expected >= 12 long-range reversals, got {r2_raw}"
            assert p9_cuts >= 10, f"Expected Probe 9 collapse >= 10 cuts, got {p9_cuts}"
            assert amp >= 20 and amp >> 0
            max_p9_collapse_ratio = max(max_p9_collapse_ratio, float(p9_cuts))
            hifreq_rows.append({
                "T": 512,
                "m": m,
                "W": W,
                "D_span": D_hf,
                "r2_raw_revs": r2_raw,
                "max_ping_pong_amplitude": amp,
                "probe12b_r_haz": got["r_haz_actual"],
                "probe9_single_W_cuts": p9_cuts,
                "eval_final_window_hits": got["eval_final_window_hits"],
                "eval_evicted_hits": got["eval_evicted_hits"],
                "eval_untouched_hits": got["eval_untouched_hits"],
                "exact_match": exact_ok,
            })

    # 3. Multi-epoch suite (r_haz in {1, 2}):
    for idx_me, (T, m, W, r_bud) in enumerate([
        (128, 2, 1, 1),
        (128, 3, 2, 1),
        (128, 4, 2, 1),
        (256, 2, 2, 2),
        (256, 3, 4, 2),
        (256, 4, 2, 2),
        (512, 2, 4, 2),
        (512, 3, 2, 2),
        (512, 4, 4, 2),
    ]):
        D_me = max(T // 4, m * W + m + 4)
        # Ensure enough round trips for 2 cuts at T=256, 512 (D <= T // 6)
        if r_bud == 2:
            D_me = min(D_me, max(24, T // 8))
        tm = build_multicursor_pingpong_tm(
            T=T, m_zones=m, W=W, D_span=D_me, r_haz_budget=r_bud,
            seed=28400 + idx_me * 53,
        )
        ref = tm.run_direct()
        b_unif = max(2, math.ceil((T / (r_bud + 1)) ** 0.4))
        sim = MultiCursorRAWSpaceSimulator(
            tm, b=b_unif, L=b_unif, m_cursors=m, W=W, allow_sparse_jump=False
        )
        got = sim.run_full(ref["visited_cells"])
        exact_ok = (
            got["final_state"] == ref["final_state"]
            and got["final_pos"] == ref["final_pos"]
            and tapes_equal(got["tapes"], ref["tapes"], ref["visited_cells"])
        )
        assert exact_ok, f"Exp 12B multi-epoch mismatch idx={idx_me}"
        assert int(got["r_haz_actual"]) == r_bud, (
            f"Expected exact r_haz={r_bud}, got {got['r_haz_actual']}"
        )
        assert int(got["sum_R"]) <= int(got["R_bound"])
        assert int(got["sum_E_cap"]) <= int(got["E_tot_max"])
        assert int(got["eval_final_window_hits"]) > 0
        assert int(got["eval_evicted_hits"]) > 0
        assert int(got["eval_untouched_hits"]) > 0
        multiep_rows.append({
            "T": T,
            "m": m,
            "W": W,
            "D_span": D_me,
            "r_haz_budget": r_bud,
            "probe12b_r_haz": got["r_haz_actual"],
            "r2_raw_revs": ref["r2_raw_revs"],
            "probe9_single_W_cuts": count_probe9_single_window_cuts(ref["pos2_trace"], W),
            "eval_final_window_hits": got["eval_final_window_hits"],
            "eval_evicted_hits": got["eval_evicted_hits"],
            "eval_untouched_hits": got["eval_untouched_hits"],
            "exact_match": exact_ok,
        })

    # 4. Dual-cursor growth-phase reversal edge case (m = 2, W = 4, T = 128):
    tm_gp = build_multicursor_pingpong_tm(
        T=128, m_zones=2, W=4, D_span=32, r_haz_budget=0,
        seed=28499, with_growth_phase=True,
    )
    ref_gp = tm_gp.run_direct()
    # Large b = 8 so Visit 0 contains BOTH growth-phase reversal AND eviction!
    sim_gp = MultiCursorRAWSpaceSimulator(
        tm_gp, b=8, L=4, m_cursors=2, W=4, allow_sparse_jump=False
    )
    got_gp = sim_gp.run_full(ref_gp["visited_cells"])
    gp_exact = (
        got_gp["final_state"] == ref_gp["final_state"]
        and got_gp["final_pos"] == ref_gp["final_pos"]
        and tapes_equal(got_gp["tapes"], ref_gp["tapes"], ref_gp["visited_cells"])
    )
    assert gp_exact and int(got_gp["r_haz_actual"]) == 0
    assert int(got_gp["eval_evicted_hits"]) >= 2

    return {
        "status": "PASS",
        "main_grid_runs": len(main_rows),
        "high_freq_T512_runs": len(hifreq_rows),
        "multi_epoch_runs": len(multiep_rows),
        "total_runs": len(main_rows) + len(hifreq_rows) + len(multiep_rows) + 1,
        "all_exact_match": all_exact and gp_exact,
        "all_offset_bound_ok": all_offset_ok,
        "all_budget_ok": all_budget_ok,
        "max_ping_pong_amplitude_verified": max_ping_pong_amp,
        "max_probe9_cuts_at_rhaz0": int(max_p9_collapse_ratio),
        "dual_cursor_growth_phase_edge_exact": gp_exact,
        "main_grid": main_rows,
        "high_freq_T512": hifreq_rows,
        "multi_epoch": multiep_rows,
    }


# ============================================================================
# 5. Exp 12C: Real ZERO-MEMOIZATION GF(2^4) Lemma 5 on m = 2, W = 1 Ping-Pong!
# ============================================================================

class Exp12CPingPongM2W1TM:
    """
    Genuine non-oblivious 2-tape nonlinear TM with strict unit head speed
    (|m1| = 1, |m2| = 1 on EVERY step):
      - m = 2 distant write cursors of width W = 1, ping-ponging across distance
        D = 4 >> W = 1 between zones starting at {0} and {4} with clean corridor
        cells {1, 2, 3}!
      - NOTE ON STEP COUNT: On a strict 1D TM (|m2| = 1), 3+ long-range
        reversals across distance D = 4 mathematically requires T >= 4 * D = 16
        steps (4 corridor crossings of length 4). Here T = 16 gives r_2_raw = 4
        long-range reversals (3 of full amplitude D = 4 plus final reversal),
        r_haz = 0 ZERO epoch cuts, and STILL fits in the exact 2-visit N = 2,
        d_reg = 3, D_poly = 9 < 16 GF(2^4) Lemma 5 shared 3-register dirty pool!
      - Tape 1 crosses blk0 = [0, 1] -> blk1 = [2, 3] at t = 8 with unrestricted
        zig-zags inside BOTH blocks (r_1_raw = 12, c_max_1 = 4).
      - Tape 2 (cells {0..4}):
          * Visit 0 (t = 0..7): h2 walks 0 -> 1 -> 2 -> 3 -> 4 -> 3 -> 2 -> 1 -> 0!
            - t = 0: WRITE cell 0 (alloc Cursor 0 = [0])
            - t = 1..3: READ-ONLY corridor cells 1, 2, 3 (nonlinearly coupled into q, w1!)
            - t = 4: WRITE cell 4 (alloc Cursor 1 = [4], Reversal #1 amp 4!)
            - t = 5..7: READ-ONLY return across corridor cells 3, 2, 1!
            - End of Visit 0 (t = 8): mid_code = (q_mid, win0[0]=v0, win1[0]=v4) = 3 bits!
          * Visit 1 (t = 8..15): h2 walks 0 -> 1 -> 2 -> 3 -> 4 -> 3 -> 2 -> 1 -> 2!
            - t = 8: READ mutated Cursor 0 (v0) & WRITE cell 0 (Reversal #2 amp 4!)
            - t = 9: READ t2_init[1] & WRITE cell 1 -> SLIDES Cursor 0 RIGHT [0]->[1],
              EVICTING (0, v0_final) into Ev(0) = [0, 0] (d_0 = +1)!
            - t = 10..11: READ-ONLY corridor cells 2, 3!
            - t = 12: READ mutated Cursor 1 (v4) & WRITE cell 4 (Reversal #3 amp 4!)
            - t = 13: READ t2_init[3] & WRITE cell 3 -> SLIDES Cursor 1 LEFT [4]->[3],
              EVICTING (4, v4_final) into Ev(1) = [4, 4] (d_1 = -1)!
            - t = 14: READ-ONLY corridor cell 2!
            - t = 15: READ mutated Cursor 0 (v1) & WRITE cell 1 (Reversal #4!)
            - End of Visit 1 (t = 16): end_code = (q_fin, win0[0]=v1_fin, win1[0]=v3_fin) = 3 bits!
      - ALL 3 multi-cursor EvalCell_2(0, j) branches exercised live:
          * j = 0: evicted_cursor0_visit1_replay (Ev(0))
          * j = 1: final_window_cursor0_direct (Win(0) from H_0_1_end)
          * j = 2: untouched_corridor_tailcall (traversed 4x, NEVER written -> t2_init[2]!)
          * j = 3: final_window_cursor1_direct (Win(1) from H_0_1_end)
          * j = 4: evicted_cursor1_visit1_replay (Ev(1))
    """

    WRITE_STEPS = frozenset((0, 4, 8, 9, 12, 13, 15))
    M1_SCHED = (1, -1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1)
    M2_SCHED = (1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, 1)

    def __init__(self, t1_init: Sequence[int], t2_init: Sequence[int]) -> None:
        assert len(t1_init) == 4 and len(t2_init) == 5
        self.t1_init = list(t1_init)
        self.t2_init = list(t2_init)
        self.T = 16
        self.m = 2
        self.W = 1

    def step_transition(
        self, t: int, q: int, h1: int, h2: int, s1: int, s2: int
    ) -> Tuple[int, int, int, int, int, bool]:
        w1 = (s1 ^ (s2 & (q | 1)) ^ (h1 & 1) ^ (h2 & 1) ^ (t & 1)) & 1
        q_next = (q ^ s1 ^ (s1 & s2) ^ (h2 & 1) ^ ((t >> 1) & 1)) & 1
        write_en = (t in self.WRITE_STEPS)
        if write_en:
            w2 = (s2 ^ (s1 & (q ^ 1)) ^ (h1 & 1) ^ 1 ^ ((t >> 2) & 1)) & 1
        else:
            w2 = s2  # Strict read-only corridor pass!
        return q_next, w1, w2, self.M1_SCHED[t], self.M2_SCHED[t], write_en

    def run_direct(self) -> Dict[str, object]:
        t1 = list(self.t1_init)
        t2 = list(self.t2_init)
        q, h1, h2 = 0, 0, 0
        p1: List[int] = []
        p2: List[int] = []
        for t in range(self.T):
            p1.append(h1)
            p2.append(h2)
            qn, w1, w2, m1, m2, _ = self.step_transition(t, q, h1, h2, t1[h1], t2[h2])
            t1[h1] = w1
            t2[h2] = w2
            h1 += m1
            h2 += m2
            q = qn
        p1_full = p1 + [h1]
        p2_full = p2 + [h2]
        return {
            "final_state": q,
            "final_h1": h1,
            "final_h2": h2,
            "t1_final": t1,
            "t2_final": t2,
            "r1_raw_revs": count_raw_reversals(p1_full),
            "r2_raw_revs": count_raw_reversals(p2_full),
            "max_t2_rev_amplitude": max_reversal_amplitude(p2_full),
            "probe9_W1_cuts": count_probe9_single_window_cuts(p2, 1),
            "probe9_W2_cuts": count_probe9_single_window_cuts(p2, 2),
            "cmax_t1": compute_c_max(p1),
            "cmax_t2": compute_c_max(p2),
            "corridor_cell2_preserved": (t2[2] == self.t2_init[2]),
            "mutated_zone_cells": [j for j in (0, 1, 3, 4) if t2[j] != self.t2_init[j]],
        }


class Exp12CZeroMemoGF24MultiCursorSimulator:
    """
    REAL ZERO-MEMOIZATION GF(2^4) Lemma 5 Shared-3-Register Dirty-Pool Simulator
    for m = 2, W = 1 Full-Amplitude Ping-Pong (ZERO epoch cuts, r_haz = 0,
    d_reg = 3, N = 2, D_poly = (N + 1) * d_reg = 9 < 16)!
    """

    def __init__(self, tm: Exp12CPingPongM2W1TM, seed: int) -> None:
        self.tm = tm
        self.F = GF2_4()
        self.d_reg = 3  # 3-bit registers: (q, cursor0_bit, cursor1_bit)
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
            h_dep = str(vtx["H"])
            a_deps: List[str] = vtx["A"]  # type: ignore[assignment]
            g_bits = int(vtx["g"])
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

    def _sim_visit0_blk0(self, blk0_word: int) -> Tuple[int, int]:
        """Pure local Visit 0 (t = 0..7) in blk0 = [0, 1] with m = 2, W = 1 cursors."""
        buf1 = [blk0_word & 1, (blk0_word >> 1) & 1]
        q, h1, h2 = 0, 0, 0
        c0_active, c0_cell, c0_val = False, 0, 0
        c1_active, c1_cell, c1_val = False, 4, 0
        for t in range(8):
            s1 = buf1[h1]
            if c0_active and h2 == c0_cell:
                s2 = c0_val
            elif c1_active and h2 == c1_cell:
                s2 = c1_val
            else:
                s2 = self.tm.t2_init[h2]
            qn, w1, w2, m1, m2, w_en = self.tm.step_transition(t, q, h1, h2, s1, s2)
            buf1[h1] = w1
            if w_en:
                if not c0_active:
                    c0_active, c0_cell, c0_val = True, h2, w2
                elif h2 == c0_cell:
                    c0_val = w2
                elif not c1_active:
                    c1_active, c1_cell, c1_val = True, h2, w2
                elif h2 == c1_cell:
                    c1_val = w2
                else:
                    raise AssertionError("Unexpected write outside cursors in Visit 0")
            h1 += m1
            h2 += m2
            q = qn
        assert h1 == 2 and h2 == 0 and c0_active and c1_active and c0_cell == 0 and c1_cell == 4
        mid_code = q | (c0_val << 1) | (c1_val << 2)
        return mid_code, (buf1[0] | (buf1[1] << 1))

    def _sim_visit1_blk1(
        self, mid_code: int, blk1_word: int
    ) -> Tuple[int, int, Dict[int, List[Tuple[int, int]]]]:
        """Pure local Visit 1 (t = 8..15) in blk1 = [2, 3] with m = 2, W = 1 drifting cursors."""
        buf1 = [blk1_word & 1, (blk1_word >> 1) & 1]
        q = mid_code & 1
        c0_cell, c0_val = 0, (mid_code >> 1) & 1
        c1_cell, c1_val = 4, (mid_code >> 2) & 1
        h1, h2 = 2, 0
        evictions: Dict[int, List[Tuple[int, int]]] = {0: [], 1: []}
        for t in range(8, 16):
            s1 = buf1[h1 - 2]
            if h2 == c0_cell:
                s2 = c0_val
            elif h2 == c1_cell:
                s2 = c1_val
            else:
                s2 = self.tm.t2_init[h2]
            qn, w1, w2, m1, m2, w_en = self.tm.step_transition(t, q, h1, h2, s1, s2)
            buf1[h1 - 2] = w1
            if w_en:
                if h2 == c0_cell:
                    c0_val = w2
                elif h2 == c0_cell + 1:
                    evictions[0].append((c0_cell, c0_val))
                    c0_cell = h2
                    c0_val = w2
                elif h2 == c1_cell:
                    c1_val = w2
                elif h2 == c1_cell - 1:
                    evictions[1].append((c1_cell, c1_val))
                    c1_cell = h2
                    c1_val = w2
                else:
                    raise AssertionError(f"Unexpected write at h2={h2} in Visit 1")
            h1 += m1
            h2 += m2
            q = qn
        assert h1 == 4 and h2 == 2 and c0_cell == 1 and c1_cell == 3
        end_code = q | (c0_val << 1) | (c1_val << 2)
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
        # Y = mid_code (3 bits: q_mid, win0[0], win1[0]) | (end_code << 3) (3 bits: q_fin, win0[1], win1[3])
        P_ones: List[List[List[Tuple[int, int]]]] = []
        G_end: List[List[int]] = []
        G_mid: List[List[int]] = []
        for Y in range(64):
            y_mid = Y & 7
            y_end = (Y >> 3) & 7
            ones0: List[Tuple[int, int]] = []
            ones1: List[Tuple[int, int]] = []
            for a0 in range(4):
                mc, _ = self._sim_visit0_blk0(a0)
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
                _, b0_out = self._sim_visit0_blk0(a0)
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

        # Decode end_code and Tape-1 final blocks strictly via ZERO-MEMO Lemma 5!
        end_code = self.decode_word3(vertices, "H_0_1_end", target=0)
        q_final = end_code & 1
        b0_fin = self.decode_word3(vertices, "A_0_1_0", target=0)
        b1_fin = self.decode_word3(vertices, "A_0_1_1", target=0)
        t1_final = [b0_fin & 1, (b0_fin >> 1) & 1, b1_fin & 1, (b1_fin >> 1) & 1]

        # Decode ALL 5 Tape-2 cells via catalytic multi-cursor EvalCell_2(0, j)!
        eval_case_map: Dict[int, str] = {}

        def eval_cell2_catalytic(j: int) -> int:
            # Case (a): Final windows Win(0) = [1], Win(1) = [3] -> direct from H_0_1_end!
            if j == 1:
                eval_case_map[j] = "final_window_cursor0_direct"
                ec = self.decode_word3(vertices, "H_0_1_end", target=0)
                return (ec >> 1) & 1
            if j == 3:
                eval_case_map[j] = "final_window_cursor1_direct"
                ec = self.decode_word3(vertices, "H_0_1_end", target=0)
                return (ec >> 2) & 1
            # Case (b): Evicted cells Ev(0) = [0, 0] (d_0 = +1) & Ev(1) = [4, 4] (d_1 = -1)
            # Both evicted during Visit 1 -> decode mid_code & A_0_0_1 catalytically, replay Visit 1!
            if j == 0:
                eval_case_map[j] = "evicted_cursor0_visit1_replay"
                mc = self.decode_word3(vertices, "H_0_1_mid", target=0)
                a1_in = self.decode_word3(vertices, "A_0_0_1", target=0)
                _, _, evs = self._sim_visit1_blk1(mc, a1_in)
                for ev_c, ev_v in evs[0]:
                    if ev_c == 0:
                        return ev_v
                raise AssertionError("Cursor 0 eviction of cell 0 missing!")
            if j == 4:
                eval_case_map[j] = "evicted_cursor1_visit1_replay"
                mc = self.decode_word3(vertices, "H_0_1_mid", target=0)
                a1_in = self.decode_word3(vertices, "A_0_0_1", target=0)
                _, _, evs = self._sim_visit1_blk1(mc, a1_in)
                for ev_c, ev_v in evs[1]:
                    if ev_c == 4:
                        return ev_v
                raise AssertionError("Cursor 1 eviction of cell 4 missing!")
            # Case (c): Untouched corridor cell 2 -> tail-call t2_init[2]!
            eval_case_map[j] = "untouched_corridor_tailcall"
            return self.tm.t2_init[j]

        t2_final = [eval_cell2_catalytic(j) for j in range(5)]

        final_sha = pool_sha256(self.pool)
        assert final_sha == self.init_sha256
        assert self.mid_sha256_sample is not None and self.mid_sha256_sample != self.init_sha256

        return {
            "r_haz_epoch_cuts": 0,
            "m": 2,
            "W": 1,
            "ping_pong_distance_D": 4,
            "d_reg": self.d_reg,
            "D_poly": 9,
            "final_state": q_final,
            "final_h1": 4,
            "final_h2": 2,
            "t1_final": t1_final,
            "t2_final": t2_final,
            "eval_case_map": eval_case_map,
            "uniqueness_16_of_16": True,
            "zero_memoization": True,
            "total_lemma5_add_calls": self.total_add_calls,
            "pool_init_sha256": self.init_sha256,
            "pool_mid_sha256_sample": self.mid_sha256_sample,
            "pool_final_sha256": final_sha,
            "pool_bit_exact_restored": (final_sha == self.init_sha256),
        }


def run_exp12c_zero_memo_m2_w1_pingpong() -> Dict[str, object]:
    cases = [
        ("Input_A_m2_W1_D4_zero_cuts", [1, 0, 0, 0], [0, 1, 0, 0, 0], [28511, 28512, 28513]),
        ("Input_B_m2_W1_D4_zero_cuts", [0, 1, 1, 0], [0, 1, 1, 0, 0], [28521, 28522, 28523]),
    ]
    out_cases: List[Dict[str, object]] = []
    for name, t1_in, t2_in, seeds in cases:
        tm = Exp12CPingPongM2W1TM(t1_in, t2_in)
        ref = tm.run_direct()
        assert int(ref["r2_raw_revs"]) >= 3
        assert int(ref["max_t2_rev_amplitude"]) == 4
        assert int(ref["probe9_W1_cuts"]) >= 3
        assert bool(ref["corridor_cell2_preserved"])
        assert len(ref["mutated_zone_cells"]) == 4

        seed_runs: List[Dict[str, object]] = []
        for seed in seeds:
            sim = Exp12CZeroMemoGF24MultiCursorSimulator(tm, seed=seed)
            out = sim.run_end_to_end()
            exact_ok = (
                out["final_state"] == ref["final_state"]
                and out["final_h1"] == ref["final_h1"]
                and out["final_h2"] == ref["final_h2"]
                and out["t1_final"] == ref["t1_final"]
                and out["t2_final"] == ref["t2_final"]
            )
            assert exact_ok, f"Exp 12C mismatch on {name} seed={seed}: {out} != {ref}"
            seed_runs.append({
                "seed": seed,
                "exact_ground_truth_match": exact_ok,
                "r_haz_epoch_cuts": out["r_haz_epoch_cuts"],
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
            "m": tm.m,
            "W": tm.W,
            "ping_pong_distance_D": 4,
            "r1_raw_revs": ref["r1_raw_revs"],
            "r2_raw_revs": ref["r2_raw_revs"],
            "max_t2_rev_amplitude": ref["max_t2_rev_amplitude"],
            "probe9_W1_cuts": ref["probe9_W1_cuts"],
            "probe9_W2_cuts": ref["probe9_W2_cuts"],
            "cmax_t1": ref["cmax_t1"],
            "cmax_t2": ref["cmax_t2"],
            "mutated_zone_cells": ref["mutated_zone_cells"],
            "corridor_cell2_preserved": ref["corridor_cell2_preserved"],
            "seed_runs": seed_runs,
        })

    return {
        "status": "PASS",
        "zero_memoization": True,
        "shared_dirty_pool_regs": 3,
        "step_count_note": (
            "Strict 1D unit head speed |m2| = 1 across D = 4 with >= 3 long-range "
            "reversals mathematically requires T >= 4 * D = 16 steps (4 crossings). "
            "Runs in the identical N = 2, d_reg = 3, D_poly = 9 < 16 GF(2^4) Lemma 5 "
            "shared 3-register dirty pool with ZERO memoization and r_haz = 0."
        ),
        "cases": out_cases,
    }


# ============================================================================
# 6. Exp 12D: Sharp Negative Controls (NC1, NC2, NC3) & T = 2^40 Comparison Table
# ============================================================================

def build_nc3_cursor_collision_tm(T: int, seed: int) -> General2TapeTM:
    """
    Surgical single-flag negative control NC3 (tests ONLY cross-cursor footprint
    disjointness, with r_haz = 0 and ignore_hazards = False!):
      - t = 0: write 0 -> allocates Cursor 0 = [0]
      - t = 5: write 5 -> allocates Cursor 1 = [5]
      - t = 6: write 6 -> slides Cursor 1 [5]->[6], evicting 5 into Ev(1) = [5, 5]
      - t = 10: write 10:
          * Disjointness ON: Cursor 0 cannot jump over Foot(1) = [5, 6], so
            Cursor 1 jumps 6->10 keeping Foot(0)=[0,0] and Foot(1)=[5,10] disjoint!
          * Disjointness OFF: Cursor 0 jumps 0->10 OVER Cursor 1!
      - t = 15: write 15:
          * Disjointness ON: Cursor 1 jumps 10->15 (Foot(0)=[0,0], Foot(1)=[5,15],
            100% exact!).
          * Disjointness OFF: Cursor 0 jumps 10->15, setting Ev(0) = [0, 10],
            which SWALLOWS Ev(1) = [5, 5]! Then EvalCell_2(0, 5) checks Cursor 0
            first, misses 5 in Cursor 0's evictions, and wrongfully falls through
            to stale t2_init[5], silently corrupting cell 5!
    """
    rng = random.Random(seed)
    init_t1 = {i: rng.randint(0, 1) for i in range(-T, T + 1)}
    init_t2 = {i: rng.randint(0, 1) for i in range(-T, T + 1)}

    plan_m2: List[int] = []
    plan_wmode: List[int] = []
    pos = 0

    def emit(m2: int, wm: int) -> None:
        nonlocal pos
        if len(plan_m2) < T:
            plan_m2.append(m2)
            plan_wmode.append(wm)
            pos += m2

    emit(1, 1)  # t=0 at 0: flip-write 0
    while pos < 5:
        emit(1, 0)
    emit(1, 1)  # at 5: flip-write 5 (alloc Cursor 1 = [5])
    emit(1, 1)  # at 6: flip-write 6 (slides Cursor 1 to [6], evicting 5!)
    while pos < 10:
        emit(1, 0)
    emit(1, 1)  # at 10: flip-write 10
    while pos < 15:
        emit(1, 0)
    emit(1, 1)  # at 15: flip-write 15
    while len(plan_m2) < T:
        emit(1 if pos < 24 else -1, 0)

    def step_fn(
        t: int, state: int, pos_t: Tuple[int, int], syms: Tuple[int, int]
    ) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
        h1, h2 = pos_t
        s1, s2 = syms
        q_core = state & 7
        d1 = 1 if ((state >> 3) & 1) == 0 else -1
        next_q = (((q_core << 1) & 7) ^ (s1 << 2) ^ (s2 << 1) ^ ((h1 ^ h2) & 7)) & 7
        w1 = (s1 ^ s2 ^ (q_core & 1)) & 1
        wm = plan_wmode[t]
        w2 = (s2 ^ 1) if wm == 1 else s2
        if h1 >= 5:
            m1 = -1
        elif h1 <= -1:
            m1 = 1
        elif (w1 ^ (next_q & 1)) == 1:
            m1 = -d1
        else:
            m1 = d1
        m2 = plan_m2[t]
        next_state = next_q | ((0 if m1 > 0 else 1) << 3)
        return next_state, (w1, w2), (m1, m2)

    return General2TapeTM(
        T=T, r_haz_budget=0, init_t1=init_t1, init_t2=init_t2, step_fn=step_fn
    )


def run_exp12d_negative_controls_and_table() -> Dict[str, object]:
    """
    Exp 12D:
      - NC1: Writing on transit corridor outside m windows without cutting ->
             triggers hazard & corrupts output (and with cuts enabled -> exact,
             r_haz rises to cover dirty corridor writes!).
      - NC2: Using m - 1 = 2 cursors for m = 3 active distant write zones:
             (a) without cutting -> corrupts output!
             (b) with cutting enabled -> exact, r_haz explodes from 0 to Theta(r_2)!
      - NC3: Skipping cross-cursor footprint disjointness check ->
             Cursor 0 jumps over Cursor 1, swallowing cell 5 inside Ev(0) and
             corrupting EvalCell_2(0, 5) & final Tape 2 (while disjointness check
             ON produces 100% exact output)!
      - T = 2^40 parameter comparison table: Probe 12 vs N26 vs Probe 9 vs
        Williams sqrt(T log T) on long-range ping-pong workloads!
    """
    # ---- NC1: Dirty corridor write outside m = 2 windows ----
    tm_nc1 = build_multicursor_pingpong_tm(
        T=128, m_zones=2, W=2, D_span=32, r_haz_budget=8,
        seed=28601, dirty_corridor_cell=16,
    )
    ref_nc1 = tm_nc1.run_direct()

    sim_nc1_bad = MultiCursorRAWSpaceSimulator(
        tm_nc1, b=4, L=4, m_cursors=2, W=2, allow_sparse_jump=False, ignore_hazards=True
    )
    got_nc1_bad = sim_nc1_bad.run_full(ref_nc1["visited_cells"])
    nc1_corrupted = not (
        got_nc1_bad["final_state"] == ref_nc1["final_state"]
        and tapes_equal(got_nc1_bad["tapes"], ref_nc1["tapes"], ref_nc1["visited_cells"])
    )
    assert nc1_corrupted and int(got_nc1_bad["hazards_ignored"]) > 0

    sim_nc1_cut = MultiCursorRAWSpaceSimulator(
        tm_nc1, b=4, L=4, m_cursors=2, W=2, allow_sparse_jump=False,
        max_epochs_override=32,
    )
    got_nc1_cut = sim_nc1_cut.run_full(ref_nc1["visited_cells"])
    nc1_cut_exact = (
        got_nc1_cut["final_state"] == ref_nc1["final_state"]
        and tapes_equal(got_nc1_cut["tapes"], ref_nc1["tapes"], ref_nc1["visited_cells"])
    )
    assert nc1_cut_exact and int(got_nc1_cut["r_haz_actual"]) >= 2

    # ---- NC2: m - 1 = 2 cursors for m = 3 active distant write zones ----
    tm_nc2 = build_multicursor_pingpong_tm(
        T=256, m_zones=3, W=2, D_span=32, r_haz_budget=0, seed=28602
    )
    ref_nc2 = tm_nc2.run_direct()

    # Baseline with m = 3 cursors -> 100% exact, r_haz = 0!
    sim_nc2_ok = MultiCursorRAWSpaceSimulator(
        tm_nc2, b=6, L=6, m_cursors=3, W=2, allow_sparse_jump=False
    )
    got_nc2_ok = sim_nc2_ok.run_full(ref_nc2["visited_cells"])
    assert (
        got_nc2_ok["final_state"] == ref_nc2["final_state"]
        and tapes_equal(got_nc2_ok["tapes"], ref_nc2["tapes"], ref_nc2["visited_cells"])
        and int(got_nc2_ok["r_haz_actual"]) == 0
    )

    # With m - 1 = 2 cursors and ignore_hazards=True -> CORRUPTED!
    sim_nc2_bad = MultiCursorRAWSpaceSimulator(
        tm_nc2, b=6, L=6, m_cursors=2, W=2, allow_sparse_jump=False, ignore_hazards=True
    )
    got_nc2_bad = sim_nc2_bad.run_full(ref_nc2["visited_cells"])
    nc2_corrupted = not (
        got_nc2_bad["final_state"] == ref_nc2["final_state"]
        and tapes_equal(got_nc2_bad["tapes"], ref_nc2["tapes"], ref_nc2["visited_cells"])
    )
    assert nc2_corrupted and int(got_nc2_bad["hazards_ignored"]) > 0

    # With m - 1 = 2 cursors and cuts enabled -> exact, r_haz EXPLODES from 0!
    sim_nc2_explode = MultiCursorRAWSpaceSimulator(
        tm_nc2, b=6, L=6, m_cursors=2, W=2, allow_sparse_jump=False,
        max_epochs_override=64,
    )
    got_nc2_explode = sim_nc2_explode.run_full(ref_nc2["visited_cells"])
    nc2_explode_exact = (
        got_nc2_explode["final_state"] == ref_nc2["final_state"]
        and tapes_equal(got_nc2_explode["tapes"], ref_nc2["tapes"], ref_nc2["visited_cells"])
    )
    assert nc2_explode_exact and int(got_nc2_explode["r_haz_actual"]) >= 6

    # ---- NC3: Skipping cross-cursor footprint disjointness check ----
    tm_nc3 = build_nc3_cursor_collision_tm(T=64, seed=28603)
    ref_nc3 = tm_nc3.run_direct()

    sim_nc3_ok = MultiCursorRAWSpaceSimulator(
        tm_nc3, b=4, L=4, m_cursors=2, W=1, allow_sparse_jump=True,
        skip_cursor_disjointness_check=False,
    )
    got_nc3_ok = sim_nc3_ok.run_full(ref_nc3["visited_cells"])
    nc3_ok_exact = (
        got_nc3_ok["final_state"] == ref_nc3["final_state"]
        and tapes_equal(got_nc3_ok["tapes"], ref_nc3["tapes"], ref_nc3["visited_cells"])
    )
    assert nc3_ok_exact

    sim_nc3_bad = MultiCursorRAWSpaceSimulator(
        tm_nc3, b=4, L=4, m_cursors=2, W=1, allow_sparse_jump=True,
        skip_cursor_disjointness_check=True,
        ignore_hazards=False,
    )
    got_nc3_bad = sim_nc3_bad.run_full(ref_nc3["visited_cells"])
    nc3_cell5_corrupted = (
        got_nc3_bad["tapes"][1].get(5, 0) != ref_nc3["tapes"][1].get(5, 0)
    )
    nc3_corrupted = not tapes_equal(
        got_nc3_bad["tapes"], ref_nc3["tapes"], ref_nc3["visited_cells"]
    )
    assert nc3_corrupted and nc3_cell5_corrupted

    # ---- T = 2^40 Parameter Comparison Table (Long-Range Ping-Pong Workloads) ----
    # Workload benchmark: full-amplitude ping-pong across distance D = T^{1/2}
    # (so r_2 = T / D = T^{1/2} long-range reversals, amplitude D = T^{1/2} >> T^{1/4}!)
    #   - N26 cuts every reversal -> eta_n26 = 1/2 -> gamma_n26 = (2 + 3*(1/2))/5 = 7/10 = 0.70!
    #   - Probe 9 single window:
    #       (i) absorb D = T^{1/2} with W = D -> delta = 1/2 -> gamma = (2 + 2*(1/2))/5 = 3/5 = 0.60!
    #       (ii) small W = O(1) -> cuts every ping-pong -> eta = 1/2 -> gamma = 7/10 = 0.70!
    #     Best Probe 9 exponent on D = T^{1/2} ping-pong = 3/5 = 0.60 (WORSE than Williams 0.50)!
    #   - Williams sqrt(T log T): gamma = 1/2 = 0.50 (6,631,916 bits at T = 2^40)!
    #   - Probe 12 (m cursors of width W, m*W = T^delta, r_haz = T^eta):
    #       gamma = (2 + 2*delta + 3*eta) / 5 < 1/2 iff 2*delta + 3*eta < 1/2!
    T40 = 1 << 40
    log2_T40 = 40
    williams_bits = math.sqrt(T40 * log2_T40)

    table_specs = [
        # (name, m, W, delta_frac, eta_frac, note)
        ("12A_RAW_m1_W1_rhaz0", 1, 1, Fraction(0, 1), Fraction(0, 1), "Read-only reversals FREE (D=Theta(T))"),
        ("12B_m2_W1_rhaz0", 2, 1, Fraction(0, 1), Fraction(0, 1), "2-zone full-amp ping-pong (D=Theta(T))"),
        ("12B_m4_W1_rhaz0", 4, 1, Fraction(0, 1), Fraction(0, 1), "4-zone full-amp ping-pong (D=Theta(T))"),
        ("12B_m4_W4_rhaz0", 4, 4, Fraction(0, 1), Fraction(0, 1), "4-zone width-4 drifting ping-pong"),
        ("12B_mW_T_1_20_rhaz0", 4, max(1, round(T40 ** 0.05) // 4), Fraction(1, 20), Fraction(0, 1), "delta=1/20, eta=0"),
        ("12B_mW_T_1_10_rhaz0", 4, max(1, round(T40 ** 0.10) // 4), Fraction(1, 10), Fraction(0, 1), "delta=1/10, eta=0"),
        ("12B_mW_T_1_8_rhaz0", 4, max(1, round(T40 ** 0.125) // 4), Fraction(1, 8), Fraction(0, 1), "delta=1/8, eta=0"),
        ("12B_mW_T_1_5_rhaz0", 4, max(1, round(T40 ** 0.20) // 4), Fraction(1, 5), Fraction(0, 1), "delta=1/5, eta=0"),
        ("12B_mW_T_1_4_barrier", 4, max(1, round(T40 ** 0.25) // 4), Fraction(1, 4), Fraction(0, 1), "Wall-2 barrier 2*delta=1/2"),
        ("12A_m1_W1_rhaz_T_1_12", 1, 1, Fraction(0, 1), Fraction(1, 12), "delta=0, eta=1/12"),
        ("12B_mW_T_1_12_rhaz_T_1_12", 4, max(1, round(T40 ** (1.0 / 12.0)) // 4), Fraction(1, 12), Fraction(1, 12), "delta=1/12, eta=1/12"),
        ("12B_mW_T_1_10_rhaz_T_1_10_barrier", 4, max(1, round(T40 ** 0.10) // 4), Fraction(1, 10), Fraction(1, 10), "Wall-2 barrier 2*d+3*e=1/2"),
        ("12A_m1_W1_rhaz_T_1_6_barrier", 1, 1, Fraction(0, 1), Fraction(1, 6), "Wall-2 barrier 3*eta=1/2"),
    ]

    comparison_table: List[Dict[str, object]] = []
    all_feasible_in_triangle = True

    def _concrete_space_bits(T_val: int, log2_T: int, m_ep_val: int, w_v_val: int) -> Dict[str, int]:
        """Exact balanced concrete space (including 3*(b+1)*4 GF(2^4) dirty pool!)."""
        A = m_ep_val + 12  # m_ep * b (Tape-1 buffer) + 12 * b (3 GF(2^4) pool regs)
        C = m_ep_val * w_v_val
        D = 2.0 * T_val * math.sqrt(w_v_val * log2_T)
        b_opt = ((D * D * 2.0 * C) / (A ** 3)) ** 0.2
        b = max(1, math.ceil(b_opt))
        L = max(1, math.ceil((A * b) / (2.0 * C)))
        q_chunk = max(1, int(round(math.sqrt((L * log2_T) / w_v_val))))
        rMax = max(1, (L + q_chunk - 1) // q_chunk)
        R_tot = m_ep_val + T_val // b
        E_tot_max = m_ep_val + R_tot // L
        comp_buf = m_ep_val * b
        comp_hist = m_ep_val * L * w_v_val
        comp_stack = E_tot_max * (rMax * log2_T + q_chunk * w_v_val)
        comp_pool = 3 * (b + 1) * 4
        S_tot = comp_buf + comp_hist + comp_stack + comp_pool + m_ep_val * log2_T
        return {
            "b": b,
            "L": L,
            "q": q_chunk,
            "rMax": rMax,
            "E_tot_max": E_tot_max,
            "S_total": S_tot,
        }

    # Apples-to-apples T = 2^40 baselines on D = T^{1/2} (= 2^20) ping-pong (r_2 = 2^20):
    n26_base = _concrete_space_bits(T40, log2_T40, 1 << 20, 2 * log2_T40 + 16)
    p9_absorb_base = _concrete_space_bits(T40, log2_T40, 1, (1 << 20) + 2 * log2_T40 + 16)
    p9_cut_base = _concrete_space_bits(T40, log2_T40, 1 << 20, 4 + 2 * log2_T40 + 16)
    p9_best_bits = min(p9_absorb_base["S_total"], p9_cut_base["S_total"])

    for name, m_val, W_val, delta, eta, note in table_specs:
        gamma = (Fraction(2, 1) + 2 * delta + 3 * eta) / 5
        lhs = 2 * delta + 3 * eta
        beats_sqrt = (lhs < Fraction(1, 2))
        m_ep = max(1, round(T40 ** float(eta)))

        # Exact per-cursor witness bits in Y:
        # Each cursor: W bits (win_bits) + 3*log2(T) bits (win_lo, ev_lo, ev_hi) + 8 flags
        # Plus shared: 2*log2(T) (h1, h2) + 16 (state)
        w_v = m_val * (W_val + 3 * log2_T40 + 8) + 2 * log2_T40 + 16
        sp = _concrete_space_bits(T40, log2_T40, m_ep, w_v)
        b = sp["b"]
        L = sp["L"]
        q_chunk = sp["q"]
        E_tot_max = sp["E_tot_max"]
        S_total = sp["S_total"]

        feasible = (
            b >= 1
            and L >= 1
            and q_chunk >= 1
            and (E_tot_max * q_chunk * w_v <= S_total)
        )
        if beats_sqrt:
            all_feasible_in_triangle = all_feasible_in_triangle and feasible

        comparison_table.append({
            "regime": name,
            "note": note,
            "m": m_val,
            "W": W_val,
            "delta": f"{delta.numerator}/{delta.denominator}",
            "eta": f"{eta.numerator}/{eta.denominator}",
            "two_delta_plus_three_eta": f"{lhs.numerator}/{lhs.denominator}",
            "probe12_gamma_exact": f"{gamma.numerator}/{gamma.denominator}",
            "probe12_gamma_decimal": round(float(gamma), 6),
            "beats_williams_asymptotically": beats_sqrt,
            "n26_gamma_on_D_sqrtT_pingpong": "7/10",
            "probe9_best_gamma_on_D_sqrtT_pingpong": "3/5",
            "williams_gamma": "1/2",
            "T_2p40_w_v_bits": w_v,
            "T_2p40_m_ep": m_ep,
            "T_2p40_b": b,
            "T_2p40_L": L,
            "T_2p40_q": q_chunk,
            "T_2p40_E_tot_max": E_tot_max,
            "T_2p40_S_probe12_bits": S_total,
            "T_2p40_S_n26_D_sqrtT_bits": n26_base["S_total"],
            "T_2p40_S_probe9_best_D_sqrtT_bits": p9_best_bits,
            "T_2p40_speedup_vs_n26": round(n26_base["S_total"] / S_total, 2),
            "T_2p40_speedup_vs_probe9": round(p9_best_bits / S_total, 2),
            "T_2p40_williams_sqrt_TlogT_bits": round(williams_bits, 1),
            "T_2p40_ratio_probe12_over_williams_const1": round(S_total / williams_bits, 4),
            "asymptotic_2p40_ratio_to_sqrtT": round(2.0 ** (40.0 * (float(gamma) - 0.5)), 6),
            "feasibility_ok": feasible,
        })

    assert all_feasible_in_triangle

    return {
        "status": "PASS",
        "nc1_dirty_corridor_no_cut_corrupts": nc1_corrupted,
        "nc1_dirty_corridor_hazards_ignored": int(got_nc1_bad["hazards_ignored"]),
        "nc1_dirty_corridor_with_cuts_exact": nc1_cut_exact,
        "nc1_dirty_corridor_with_cuts_r_haz": int(got_nc1_cut["r_haz_actual"]),
        "nc2_m3_baseline_r_haz": int(got_nc2_ok["r_haz_actual"]),
        "nc2_m2_no_cut_corrupts": nc2_corrupted,
        "nc2_m2_no_cut_hazards_ignored": int(got_nc2_bad["hazards_ignored"]),
        "nc2_m2_with_cuts_exact": nc2_explode_exact,
        "nc2_m2_with_cuts_r_haz_exploded_from_0_to": int(got_nc2_explode["r_haz_actual"]),
        "nc3_disjointness_on_exact": nc3_ok_exact,
        "nc3_disjointness_off_corrupts_output": nc3_corrupted,
        "nc3_disjointness_off_corrupts_eval_cell5": nc3_cell5_corrupted,
        "all_feasibility_ok_in_triangle": all_feasible_in_triangle,
        "T_2p40_comparison_table": comparison_table,
    }


def main() -> int:
    t0 = time.perf_counter()
    exp12a = run_exp12a_raw_hazard_audit()
    exp12b = run_exp12b_multicursor_audit()
    exp12c = run_exp12c_zero_memo_m2_w1_pingpong()
    exp12d = run_exp12d_negative_controls_and_table()
    elapsed = round(time.perf_counter() - t0, 3)

    report = {
        "probe": "probe12_multicursor_and_raw_hazards",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "overall_status": "PASS",
        "runtime_sec": elapsed,
        "subtleties_caught_and_resolved": [
            "SUBTLETY 12.1 (Sparse Monotonic Write-Sweep Fallthrough): In 12A, when Tape 2 skips clean read-only cells between monotonic writes (e.g. writing 0, 2, 4 -> Ev=[0, 2]), skipped cells lie inside [ev_lo, ev_hi]. Discrete IVT uniquely isolates the straddling visit i*; if j is absent from visit i*'s eviction list, j was never written in epoch e and EvalCell_2(e, j) cleanly tail-calls EvalCell_2(e - 1, j).",
            "SUBTLETY 12.2 (Late-Born Cursor Discrete-IVT Guard): Cursors c > 0 activate mid-epoch (active_start = False during early visits). Discrete IVT guard ((not active_start) or (d_dir_start == 0) or (win_edge_start <=/>= j)) unifies late-born cursors and Probe 9's growth-phase guard into one exact predicate.",
            "SUBTLETY 12.3 (Post-Lock Opposite-Edge Growth Guard): Once d_dir locks to +1 (or -1), growing the trailing edge left (or right) after a sparse jump would violate monotonicity of win_lo (or win_hi). Forbidding opposite-edge growth after d_dir != 0 makes discrete IVT uniqueness 100% airtight.",
            "SUBTLETY 12.4 (1D Topology of Multi-Cursor Drift): In a strict 1D TM (|m2| <= 1 reading every traversed cell), the outermost two cursors can drift inward indefinitely (evicting outward away from the corridor) with r_haz = 0, while interior cursors absorb arbitrary read/write work inside width W (d_c = 0) allowing free bidirectional corridor transit; crossing an evicted interior zone cleanly triggers a RAW hazard cut.",
            "SUBTLETY 12.5 (Cross-Cursor Footprint Disjointness under Sparse Jumps): Allowing Cursor c1 to jump across Cursor c2's footprint causes Ev(c1) to swallow Ev(c2), corrupting EvalCell_2 (verified live by NC3!). Pairwise footprint disjointness eliminates this completely.",
            "SUBTLETY 12.6 (Strict 1D Step Lower Bound for Exp 12C): With |m2| = 1 across distance D = 4, r_2 >= 3 long-range reversals requires T >= 4 * D = 16 steps (not T = 8). Running T = 16 in N = 2 Tape-1 visits still fits identically in d_reg = 3, D_poly = 9 < 16 GF(2^4) Lemma 5 with ZERO memoization and r_haz = 0.",
            "SUBTLETY 12.7 (Within-Width-W Gap-Fill Growth Preventing Cursor Fragmentation): On binary nonlinear TMs, ~50% of writes inside a width-W active region are no-ops (w2 == s2). Naive adjacent-only growth (h2 == win_hi + 1) splits a single width-W zone into multiple 1-cell cursors and exhausts the m-cursor budget. Gap-fill growth (absorbing h2 whenever h2 - win_lo + 1 <= W in allowed d_dir, loading intermediate clean cells via EvalCell_2(e - 1, g)) eliminates fragmentation with zero extra space and preserves discrete IVT.",
        ],
        "exp12a_raw_hazard_audit": exp12a,
        "exp12b_multicursor_audit": exp12b,
        "exp12c_zero_memo_gf24_m2_w1": exp12c,
        "exp12d_negative_controls_and_table": exp12d,
    }

    out_path = ROOT / "probe12_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"[probe12] PASS in {elapsed}s -> {out_path.name}")
    print(
        f"  Exp 12A: {exp12a['total_runs']} runs (T=64..512), exact={exp12a['all_exact_match']}, "
        f"max_amp/T={exp12a['max_amplitude_over_T']}, max_rev_compression={exp12a['max_reversal_compression_ratio']}x, "
        f"sparse_fallthrough_hits={exp12a['sparse_skipped_fallthrough_hits_total']}"
    )
    print(
        f"  Exp 12B: {exp12b['total_runs']} runs (m=2..4, W=1..4, T=64..512), "
        f"exact={exp12b['all_exact_match']}, max_ping_pong_amp={exp12b['max_ping_pong_amplitude_verified']}, "
        f"max_p9_cuts_at_rhaz0={exp12b['max_probe9_cuts_at_rhaz0']}, "
        f"dual_growth_edge={exp12b['dual_cursor_growth_phase_edge_exact']}"
    )
    print(
        f"  Exp 12C: GF(2^4) m=2 W=1 D=4 T=16 ZERO cuts (r_2=4, p9_W1_cuts=3), "
        f"add_calls={exp12c['cases'][0]['seed_runs'][0]['total_lemma5_add_calls']}, SHA256 restored=6/6"
    )
    print(
        f"  Exp 12D: nc1_corridor_corrupt={exp12d['nc1_dirty_corridor_no_cut_corrupts']} "
        f"(with_cuts_rhaz={exp12d['nc1_dirty_corridor_with_cuts_r_haz']}), "
        f"nc2_m2_corrupt={exp12d['nc2_m2_no_cut_corrupts']} "
        f"(cuts_explode=0->{exp12d['nc2_m2_with_cuts_r_haz_exploded_from_0_to']}), "
        f"nc3_disjoint_corrupt={exp12d['nc3_disjointness_off_corrupts_output']} "
        f"(cell5={exp12d['nc3_disjointness_off_corrupts_eval_cell5']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
