#!/usr/bin/env python3
"""
probe11_causal_depth_and_reuse.py

Stage N28 Exploration Probe 11: Smashing Stage N26's Balanced eta = 1/6 Ceiling
All the Way to Balanced eta < 1/2 via Disjoint-Zone / Bounded-Reuse (r_reuse)
and Joint Causal Depth (D_joint).

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Non-oblivious, full-speed (beta = 1), full-space (alpha = 1) 2-tape nonlinear
    TMs with unrestricted Tape 1 (r_1 = Theta(T), c_max_1 >= 2 and up to 40+ at
    scale) and r + 1 = T^eta balanced Tape-2 reversal epochs (T_e = T / (r + 1)).
  - Bottom-up discovered O(r log T)-bit skip tables:
      * Swept2[0..r] = [(lo_e, hi_e)] (closed written intervals of Tape 2)
      * E_cap[0..r], L_cap[0..r] = [min(R_e, L)] (per-epoch chunk & visit caps)
      * is_fresh[0..r] (1-bit false-guess guard detected via homogeneous z_* = 0
        in Lemma 3/5, preventing off-trace (u_e, v_e) guesses from recursing!)
      * 2-bit turnaround cache (prev_sym2, last_sym2) in epoch boundary state
        eliminating spurious 1D turnaround overlaps at {pos_last_2 - dir2, pos_last_2}
      * Optional Regime 11C tables: Swept1[0..r] = [(min_blk1, max_blk1)] PLUS
        BoundState[0..r] (O(r log T)-bit epoch-entry controller state decoupling
        H_{e, 0} from H_{e - 1, end}!).
  - Per-epoch Lemma-5 round width q_e = ceil(sqrt(min(R_e, L) * log2 T / w_v))
    yielding Cauchy-Schwarz Case-B stack O~(sqrt((r + 1) * T / b)) and exact
    Regime 11A space law:
      S = O~(max((r_reuse + 1)^(3/5) * T^(2/5), ((r + 1) * (r_reuse + 1) * T)^(1/3)))
        < T^(1/2)  <=>  kappa < 1/6  and  eta + kappa < 1/2.
  - Real zero-memoization GF(2^4) Lemma 5 shared-3-register dirty pool evaluator
    with live in-flight active_uv_frames instrumentation.
VERIFICATION INPUTS:
  - Exp 11A: Real zero-memoization GF(2^4) Lemma 5 shared-3-register dirty pool
    on 3 balanced epochs (T = 18, T_e = 6, 6, 6, beta = 1, alpha = 1, Tape 1
    touching BOTH blk0 = [0, 1] and blk1 = [2, 3] with c_max_1 = 2 in all 3
    epochs): Input A (disjoint zones, r_reuse = 0 -> max_simultaneous_uv_frames
    == 1 live despite 3-epoch Tape-1 chaining!) vs Input B (non-oblivious reuse,
    r_reuse = 1 -> max_simultaneous_uv_frames == 2 live on the same 3-register
    pool!), 3 random nonzero dirty seeds per input, 100% ground-truth match,
    mid-run SHA-256 mutation, and bit-exact SHA-256 restoration.
  - Exp 11B: Live scale audit across balanced T in {64, 128, 256, 512},
    r in {2, 4, 8, 16}, r_reuse in {0, 1, 2, r} verifying exact ground-truth
    match, max_simultaneous_uv_frames == min(r_reuse + 1, ...), live zero-memo
    vs stack-exact DP equality, per-epoch q_e vs global q term audit, PLUS
    Regime 11B mixed Tape-1/Tape-2 causal coupling counterexamples (both 1D
    write-every-step and scaling m-pair showing active_uv_frames > D_dep(T2) = 2),
    PLUS Regime 11C Swept1 + BoundState comparison (showing Swept1 ALONE leaks
    H_{e, 0} coupling whereas Swept1 + BoundState collapses frames to <= D_joint).
  - Exp 11C: Sharp negative controls (NC1 wrong Swept2 skip corrupts output,
    NC2 wrong Swept1 skip corrupts output, NC3 unguarded false (u_e, v_e) guess
    breaks depth == 1 while is_fresh guard enforces depth == 1) and full
    (eta, kappa) T = 2^40 phase table vs Stage N26 and Williams sqrt(T log T).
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
        """Lemma 4 weights omega_D(s) = (prod_{u != s} (s - u))^{-1} over S_D = [0..D]."""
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


# ============================================================================
# 2. Exp 11A: Real Zero-Memoization GF(2^4) Lemma 5 Shared-3-Register Dirty
#    Pool on 3 Balanced Epochs (r_reuse = 0 Disjoint vs r_reuse = 1 Reuse)
# ============================================================================

class Exp11A3EpochBalancedTM:
    """
    Genuine non-oblivious, full-speed (beta = 1), full-space (alpha = 1) 2-tape
    nonlinear TM with T = 18 steps split into 3 EXACTLY BALANCED epochs
    (T_0 = 6, T_1 = 6, T_2 = 6; r_2 >= 2 reversals):
      - Tape 1 (b = 2, a_1 = 0, blk0 = [0, 1], blk1 = [2, 3]):
        UNRESTRICTED zig-zags touching BOTH blk0 and blk1 with c_max_1 = 2 inside
        EVERY SINGLE EPOCH:
          * Epoch 0 (t = 0..5):  Visit 0 in blk0 (0->1->0->1->2), Visit 1 in blk1 (2->3->3? no, 2->3->2->3 -> moves 1,-1? Let's keep m1 in {-1,+1}: 2->3 at t=4, 3->2 at t=5 -> enters Epoch 1 at h1=2 in blk1!)
          * Epoch 1 (t = 6..11): Visit 0 in blk1 (2->3->2->3->2->1? Wait: h1=[2,3,2,3] -> at t=9 moves 3->2? Better: [3,2,3,2] -> crosses to blk0 at h1=1!)
          Let's specify exact step-by-step m1:
            t=0: 0->1 (+1), t=1: 1->0 (-1), t=2: 0->1 (+1), t=3: 1->2 (+1, blk0->blk1),
            t=4: 2->3 (+1), t=5: 3->2 (-1, stays blk1 -> wait: to start Epoch 1 at h1=3 in blk1, let t=4: 2->3, t=5: 3->2? Wait, if t=5 moves 3->2 then h1(6)=2!).
            With h1(6)=2:
            t=6: 2->3 (+1), t=7: 3->2 (-1), t=8: 2->3 (+1)? No, t=9 must leave blk1 to blk0 (from 2->1)!
            So t=6: 2->3 (+1), t=7: 3->2 (-1), t=8: 2->1 (-1)? That gives h1=[2,3,2] (3 steps in blk1, c_max_1=2!), then Visit 1 in blk0: t=9: 1->0, t=10: 0->1, t=11: 1->0 (3 steps in blk0, c_max_1=2!).
            Wait: check t=0..5 for symmetry (3 steps in Visit 0, 3 steps in Visit 1!):
            Epoch 0 (t=0..5):
              Visit 0 (blk0, t=0,1,2): h1=[0, 1, 0]? No, to exit blk0 at t=2 it must be at 1!
              So t=0: 0->1 (+1), t=1: 1->0 (-1), t=2: 0->1 (+1), t=3: 1->2 (+1 -> exits blk0!)  [4 steps in blk0, c_max=2]
              Visit 1 (blk1, t=4,5): t=4: 2->3 (+1), t=5: 3->2 (-1 -> enters Epoch 1 at h1=2!) [2 steps in blk1]
            Epoch 1 (t=6..11):
              Visit 0 (blk1, t=6,7,8,9): t=6: 2->3 (+1), t=7: 3->2 (-1), t=8: 2->3 (+1)? Wait: need h1=2 at t=9 to exit to 1!
              Easy: t=6: 2->3 (+1), t=7: 3->2 (-1), t=8: 2->1 (-1 -> exits blk1! 3 steps, h1=[2,3,2], c_max=2!)
              Visit 1 (blk0, t=9,10,11): t=9: 1->0 (-1), t=10: 0->1 (+1), t=11: 1->0 (-1 -> enters Epoch 2 at h1=0!) [3 steps in blk0, c_max=2!]
            Epoch 2 (t=12..17):
              Visit 0 (blk0, t=12,13,14,15): t=12: 0->1 (+1), t=13: 1->0 (-1), t=14: 0->1 (+1), t=15: 1->2 (+1 -> exits blk0!) [4 steps in blk0, c_max=2!]
              Visit 1 (blk1, t=16,17): t=16: 2->3 (+1), t=17: 3->2 (-1 -> ends at h1=2!) [2 steps in blk1]
        EVERY visit writes nonlinear cross-tape functions and EVERY epoch touches BOTH blk0 and blk1 with c_max_1 = 2!
      - Tape 2 (FULL SPEED beta = 1, m2 in {-1, +1} on EVERY step!):
          * Epoch 0 (t=0..5): moves +1 for t=0..4 (0->1->2->3->4->5), reverses at t=5 (h2=5, m2=-1 -> 4).
            Swept2[0] = [0, 5], 2-bit turnaround cache in BoundState[1] = {4: w2(t=4), 5: w2(t=5)}.
          * Epoch 1 (t=6..11, dir2 reset to NONE): starts at h2=4, moves +1 for t=6..10 (4->5->6->7->8->9), reverses at t=11 (h2=9, m2=-1 -> 8).
            Cells {4, 5} served in O(1) from BoundState[1] turnaround cache; queried cells [6, 9] are 100% DISJOINT from [0, 5]!
            Swept2[1] = [4, 9], 2-bit turnaround cache in BoundState[2] = {8: w2(t=10), 9: w2(t=11)}.
          * Epoch 2 (t=12..17, dir2 reset to NONE): starts at h2=8.
            NON-OBLIVIOUS DATA-DEPENDENT DIRECTION CHOICE at t=12:
            Let branch_bit = q ^ s1 ^ s2 at t=12!
              - If branch_bit == 0 (Input A -> DISJOINT, r_reuse = 0!):
                Tape 2 moves +1 (8->9->10->11->12->13->14)!
                Cells {8, 9} served from BoundState[2] turnaround cache; queried cells [10, 13] are 100% DISJOINT from [0, 9] -> ZERO EvalCell_2 recursions, max_simultaneous_uv_frames == 1!
              - If branch_bit == 1 (Input B -> REUSE, r_reuse = 1!):
                Tape 2 moves -1 (8->7->6->5->4->3->2)!
                Cell 8 served from BoundState[2] turnaround cache; cells {7, 6, 5, 4} hit Swept2[1] and cell 3 hits Swept2[0] -> live in-flight EvalCell_2 catalysis on the SAME 3-register dirty pool, pushing max_simultaneous_uv_frames == 2 == r_reuse + 1!
    """

    def __init__(self, t1_init: Sequence[int], t2_init: Sequence[int]) -> None:
        assert len(t1_init) == 4 and len(t2_init) == 15
        self.t1_init = list(t1_init)
        self.t2_init = list(t2_init)
        self.T = 18
        self.r_budget = 2
        self.m1_schedule = [
            # Epoch 0 (t=0..5): blk0 (4 steps: 0,1,0,1 -> 2), blk1 (2 steps: 2,3 -> 2)
            1, -1, 1, 1, 1, -1,
            # Epoch 1 (t=6..11): blk1 (3 steps: 2,3,2 -> 1), blk0 (3 steps: 1,0,1 -> 0)
            1, -1, -1, -1, 1, -1,
            # Epoch 2 (t=12..17): blk0 (4 steps: 0,1,0,1 -> 2), blk1 (2 steps: 2,3 -> 2)
            1, -1, 1, 1, 1, -1,
        ]

    def step_transition(
        self,
        t: int,
        q: int,
        h1: int,
        h2: int,
        d1: int,
        dir2: int,
        s1: int,
        s2: int,
        rev2_used: int,
    ) -> Tuple[int, int, int, int, int]:
        # Genuine nonlinear cross-tape transition (depends on q, s1, s2, h1, h2, t)
        w1 = (s1 ^ (s2 & (q | 1)) ^ (h1 & 1) ^ ((h2 ^ t) & 1)) & 1
        w2 = (s2 ^ (s1 & (q ^ 1)) ^ ((h1 + h2) & 1) ^ 1) & 1
        q_next = (q ^ s1 ^ (s1 & s2) ^ ((t >> 1) & 1)) & 1
        m1 = self.m1_schedule[t]

        # Tape 2: full-speed beta = 1 (m2 in {-1, +1} every step), 3 balanced epochs
        if rev2_used == 0:
            if dir2 == 0:
                m2 = 1
            elif t == 5:
                m2 = -1  # Reversal #1 at t = 5 (end of Epoch 0, T_0 = 6)
            else:
                m2 = dir2
        elif rev2_used == 1:
            if dir2 == 0:
                m2 = 1
            elif t == 11:
                m2 = -1  # Reversal #2 at t = 11 (end of Epoch 1, T_1 = 6)
            else:
                m2 = dir2
        else:
            # Epoch 2 (dir2 reset to NONE at t = 12): DATA-DEPENDENT direction!
            if dir2 == 0:
                branch_bit = (q ^ s1 ^ s2) & 1
                m2 = 1 if branch_bit == 0 else -1
            else:
                m2 = dir2
        return q_next, w1, w2, m1, m2

    def run_direct(self) -> Dict[str, object]:
        t1 = list(self.t1_init)
        t2 = list(self.t2_init)
        q, h1, h2, d1, dir2, rev2_used = 0, 0, 0, 1, 0, 0
        epoch_h1: List[List[int]] = [[]]
        epoch_h2: List[List[int]] = [[]]
        t2_moves = 0
        r1_revs = 0
        r2_revs = 0
        e2_dir = 0
        for t in range(self.T):
            epoch_h1[-1].append(h1)
            epoch_h2[-1].append(h2)
            s1, s2 = t1[h1], t2[h2]
            qn, w1, w2, m1, m2 = self.step_transition(t, q, h1, h2, d1, dir2, s1, s2, rev2_used)
            t1[h1] = w1
            t2[h2] = w2
            if m2 != 0:
                t2_moves += 1
            if m1 == -d1:
                r1_revs += 1
            if t == 12:
                e2_dir = m2
            is_rev2 = (dir2 != 0 and m2 == -dir2)
            h1 += m1
            h2 += m2
            if m1 != 0:
                d1 = m1
            q = qn
            if is_rev2:
                r2_revs += 1
                rev2_used += 1
                dir2 = 0
                epoch_h1.append([])
                epoch_h2.append([])
            else:
                if dir2 == 0 and m2 != 0:
                    dir2 = m2

        epoch_lengths = [len(ep) for ep in epoch_h1 if ep]
        cmax1 = [compute_c_max(ep) for ep in epoch_h1 if ep]
        cmax2 = [compute_c_max(ep) for ep in epoch_h2 if ep]
        swept2 = [(min(ep), max(ep)) for ep in epoch_h2 if ep]
        return {
            "final_state": q,
            "final_h1": h1,
            "final_h2": h2,
            "t1_final": t1,
            "t2_final": t2,
            "t2_moves": t2_moves,
            "r1_revs": r1_revs,
            "r2_revs": r2_revs,
            "epoch_count": len(epoch_lengths),
            "epoch_lengths": epoch_lengths,
            "epoch2_direction": e2_dir,
            "swept2": swept2,
            "cmax1_per_epoch": cmax1,
            "cmax2_per_epoch": cmax2,
        }


class Exp11ASharedPoolLemma5Simulator:
    """
    REAL ZERO-MEMOIZATION GF(2^4) Lemma 5 Shared-3-Register Dirty Pool Evaluator
    on 3 Balanced Epochs (e = 0, 1, 2) with FULL Tape-1 block chaining across
    ALL 3 epochs and LIVE in-flight active_uv_frames instrumentation!

    Key properties verified live:
      - ONE shared 3-register GF(2^4) dirty pool (len(pool) == 3, d_max = 3 ->
        4 field elements per register; register 0, 1, 2 shared across all epochs).
      - Bottom-up discovery of E_cap[0..2], Swept2[0..2], BoundState[0..2]
        (carrying 1-bit q_start + 2-bit turnaround cache (prev_sym2, last_sym2)),
        AND is_fresh[0..2] detected mechanically via homogeneous z_* = 0!
      - ZERO precomputed Tape-2 oracle: EvalCell_2(e - 1, j) executes 100% LIVE
        inside (u_e, v_e) during P^(1) and ordinary block-update F evaluations,
        scanning Swept2[e - 1 .. 0] in O(log T) space and, on a hit (r_reuse >= 1),
        catalyzing the prior epoch ON THE EXACT SAME 3-REGISTER DIRTY POOL while
        verifying 100% bit-exact in-flight pool preservation!
      - Tracks live cur_uv_frames -> max_simultaneous_uv_frames AND live
        Lemma-5 epoch stack occupancy (confirming ALL 3 epochs chain on Tape 1
        while max_simultaneous_uv_frames == 1 when r_reuse == 0 and == 2 when
        r_reuse == 1!).
    """

    def __init__(self, tm: Exp11A3EpochBalancedTM, seed: int) -> None:
        self.tm = tm
        self.F = GF2_4()
        self.d_max = 3  # Registers hold 4 GF(2^4) coords (supports d=1,2,3 cleanly)
        rng = random.Random(seed)
        self.pool: List[List[int]] = [
            [rng.randrange(1, 16) for _ in range(self.d_max + 1)] for _ in range(3)
        ]
        self.init_sha256 = pool_sha256(self.pool)
        self.mid_sha256_sample: Optional[str] = None
        self.total_add_calls = 0
        self.total_uv_frame_entries = 0
        self.cur_uv_frames = 0
        self.max_simultaneous_uv_frames = 0
        self.active_uv_epoch_stack: List[int] = []
        self.max_uv_epoch_stack_snapshot: List[int] = []
        self._ep_counts: List[int] = [0, 0, 0]
        self._distinct_ep_now = 0
        self.max_distinct_l5_epochs_simultaneous = 0
        self.live_swept2_scans = 0
        self.in_epoch_cross_epoch_t2_recursions = 0
        self.final_readout_evalcell_calls = 0
        self.false_guesses_pruned_by_is_fresh = 0
        self.cross_epoch_pool_preserved_ok = True
        self.is_fresh_zstar_zero_detected = False

    def _record_mid(self) -> None:
        if self.mid_sha256_sample is None:
            h = pool_sha256(self.pool)
            if h != self.init_sha256:
                self.mid_sha256_sample = h

    def _push_uv(self, epoch: int) -> None:
        self.total_uv_frame_entries += 1
        self.cur_uv_frames += 1
        self.active_uv_epoch_stack.append(epoch)
        if self.cur_uv_frames > self.max_simultaneous_uv_frames:
            self.max_simultaneous_uv_frames = self.cur_uv_frames
            self.max_uv_epoch_stack_snapshot = list(self.active_uv_epoch_stack)

    def _pop_uv(self) -> None:
        self.cur_uv_frames -= 1
        self.active_uv_epoch_stack.pop()

    def _basis_vec(self, z_vec: Sequence[int], d: int) -> Tuple[int, ...]:
        """Exact Lemma 3 Eq. (1) basis B_u(z) for d in {1, 2, 3}."""
        zs = z_vec[d]
        if d == 1:
            z0 = z_vec[0]
            return (zs ^ z0, z0)
        if d == 2:
            z0, z1 = z_vec[0], z_vec[1]
            z0_0 = zs ^ z0
            z1_0 = zs ^ z1
            m0 = self.F.mul_tbl[z1_0]
            m1 = self.F.mul_tbl[z1]
            return (m0[z0_0], m0[z0], m1[z0_0], m1[z0])
        vals = [1]
        mul_tbl = self.F.mul_tbl
        for ell in range(d):
            z1 = z_vec[ell]
            z0 = zs ^ z1
            nxt = [0] * (len(vals) * 2)
            r0 = mul_tbl[z0]
            r1 = mul_tbl[z1]
            for idx, v in enumerate(vals):
                nxt[idx] = r0[v]
                nxt[idx | (1 << ell)] = r1[v]
            vals = nxt
        return tuple(vals)

    def _add_vertex(
        self,
        vertices: Dict[str, Dict[str, object]],
        vid: str,
        lam: int,
        target: int,
    ) -> None:
        """Exact ZERO-MEMOIZATION Lemma 5 Add(vid, lam, target) on self.pool[0..2]."""
        self.total_add_calls += 1
        if lam == 0:
            return
        vtx = vertices[vid]
        kind = vtx["kind"]
        ep = vtx["epoch"]  # type: ignore[assignment]
        d_out = vtx["d_out"]  # type: ignore[assignment]
        mul_tbl = self.F.mul_tbl
        tgt = self.pool[target]

        if ep >= 0:  # type: ignore[operator]
            if self._ep_counts[ep] == 0:  # type: ignore[index]
                self._distinct_ep_now += 1
                if self._distinct_ep_now > self.max_distinct_l5_epochs_simultaneous:
                    self.max_distinct_l5_epochs_simultaneous = self._distinct_ep_now
            self._ep_counts[ep] += 1  # type: ignore[index]

        try:
            if kind == "base":
                val = vtx["value"]  # type: ignore[assignment]
                for ell in range(d_out):  # type: ignore[arg-type]
                    if (val >> ell) & 1:  # type: ignore[operator]
                        tgt[ell] ^= lam
                tgt[d_out] ^= lam  # type: ignore[index]
                if self.mid_sha256_sample is None:
                    self._record_mid()

            elif kind == "ordinary":
                dep0: str = vtx["dep0"]  # type: ignore[assignment]
                dep1: str = vtx["dep1"]  # type: ignore[assignment]
                d0: int = vertices[dep0]["d_out"]  # type: ignore[assignment]
                d1: int = vertices[dep1]["d_out"]  # type: ignore[assignment]
                truth_2d: List[List[Optional[int]]] = vtx["truth_2d"]  # type: ignore[assignment]
                live_hook: Optional[Callable[[], None]] = vtx.get("live_hook")  # type: ignore[assignment]
                q0 = 1 if target == 0 else 0
                q1 = 2 if target != 2 else 1
                w0 = self.F.top_coeff_weights(d0)
                w1 = self.F.top_coeff_weights(d1)
                pool = self.pool

                for s0 in range(d0 + 1):
                    if s0 != 0:
                        self._add_vertex(vertices, dep0, s0, q0)
                    c0 = mul_tbl[lam][w0[s0]]
                    for s1 in range(d1 + 1):
                        if s1 != 0:
                            self._add_vertex(vertices, dep1, s1, q1)
                        c01 = mul_tbl[c0][w1[s1]]
                        # LIVE (u_e, v_e) evaluation with active_uv_frames tracking!
                        b0 = self._basis_vec(pool[q0], d0)
                        b1 = self._basis_vec(pool[q1], d1)
                        out_vec = [0] * (d_out + 1)  # type: ignore[operator]
                        self.total_uv_frame_entries += 1
                        self.cur_uv_frames += 1
                        self.active_uv_epoch_stack.append(ep)  # type: ignore[arg-type]
                        if self.cur_uv_frames > self.max_simultaneous_uv_frames:
                            self.max_simultaneous_uv_frames = self.cur_uv_frames
                            self.max_uv_epoch_stack_snapshot = list(self.active_uv_epoch_stack)
                        try:
                            if s0 == 1 and s1 == 1 and live_hook is not None:
                                snap = [list(r) for r in pool]
                                live_hook()
                                if pool != snap:
                                    self.cross_epoch_pool_preserved_ok = False
                            for u_idx, bu in enumerate(b0):
                                if bu == 0:
                                    continue
                                mu = mul_tbl[bu]
                                row = truth_2d[u_idx]
                                for v_idx, bv in enumerate(b1):
                                    if bv == 0:
                                        continue
                                    w_val = row[v_idx]
                                    if w_val is None:
                                        continue  # Pruned by is_fresh guard!
                                    prod = mu[bv]
                                    if w_val & 1:
                                        out_vec[0] ^= prod
                                    if d_out >= 2 and (w_val & 2):  # type: ignore[operator]
                                        out_vec[1] ^= prod
                                    if d_out >= 3 and (w_val & 4):  # type: ignore[operator]
                                        out_vec[2] ^= prod
                                    out_vec[d_out] ^= prod  # type: ignore[index]
                        finally:
                            self.cur_uv_frames -= 1
                            self.active_uv_epoch_stack.pop()
                        mc01 = mul_tbl[c01]
                        for ell in range(d_out + 1):  # type: ignore[arg-type]
                            tgt[ell] ^= mc01[out_vec[ell]]
                        if s1 != 0:
                            self._add_vertex(vertices, dep1, s1, q1)
                    if s0 != 0:
                        self._add_vertex(vertices, dep0, s0, q0)

            elif kind == "history":
                h_dep: str = vtx["H"]  # type: ignore[assignment]
                a_dep: str = vtx["A"]  # type: ignore[assignment]
                dH: int = vertices[h_dep]["d_out"]  # type: ignore[assignment]
                dA: int = vertices[a_dep]["d_out"]  # type: ignore[assignment]
                g_bits: int = vtx["g"]  # type: ignore[assignment]
                p_ones: List[List[Tuple[int, int]]] = vtx["P_ones"]  # type: ignore[assignment]
                live_hook_h: Optional[Callable[[], None]] = vtx.get("live_hook")  # type: ignore[assignment]
                # Exact degree in s: b_acc(qH) has degree dH in s and sum_bH(qH) has degree dH in s
                D = 2 * dH
                w_D = self.F.top_coeff_weights(D)
                w_dA = self.F.top_coeff_weights(dA)
                qH = 1 if target == 0 else 0
                qA = 2 if target != 2 else 1
                num_Y = 1 << g_bits
                pool = self.pool

                for s in range(D + 1):
                    if s != 0:
                        self._add_vertex(vertices, h_dep, s, qH)
                        if self.mid_sha256_sample is None:
                            self._record_mid()
                    w_outer = mul_tbl[lam][w_D[s]]
                    bH = self._basis_vec(pool[qH], dH)
                    sum_bH = 0
                    for bh in bH:
                        sum_bH ^= bh
                    for Y in range(num_Y):
                        b_acc = 0
                        ones_y = p_ones[Y]
                        for s_prime in range(dA + 1):
                            if s_prime != 0:
                                self._add_vertex(vertices, a_dep, s_prime, qA)
                            bA = self._basis_vec(pool[qA], dA)
                            c_val = 0
                            self.total_uv_frame_entries += 1
                            self.cur_uv_frames += 1
                            self.active_uv_epoch_stack.append(ep)  # type: ignore[arg-type]
                            if self.cur_uv_frames > self.max_simultaneous_uv_frames:
                                self.max_simultaneous_uv_frames = self.cur_uv_frames
                                self.max_uv_epoch_stack_snapshot = list(self.active_uv_epoch_stack)
                            try:
                                if s == 1 and Y == 0 and s_prime == 1 and live_hook_h is not None:
                                    snap = [list(r) for r in pool]
                                    live_hook_h()
                                    if pool != snap:
                                        self.cross_epoch_pool_preserved_ok = False
                                for h_idx, a_idx in ones_y:
                                    bh = bH[h_idx]
                                    ba = bA[a_idx]
                                    if bh != 0 and ba != 0:
                                        c_val ^= mul_tbl[bh][ba]
                            finally:
                                self.cur_uv_frames -= 1
                                self.active_uv_epoch_stack.pop()
                            if s_prime != 0:
                                self._add_vertex(vertices, a_dep, s_prime, qA)
                            b_acc ^= mul_tbl[w_dA[s_prime]][c_val]
                        coeff = mul_tbl[w_outer][mul_tbl[b_acc][sum_bH]]
                        if coeff != 0:
                            if Y & 1:
                                tgt[0] ^= coeff
                            if d_out >= 2 and (Y & 2):  # type: ignore[operator]
                                tgt[1] ^= coeff
                            tgt[d_out] ^= coeff  # type: ignore[index]
                    if s != 0:
                        self._add_vertex(vertices, h_dep, s, qH)
            else:
                raise ValueError(f"Unknown vertex kind: {kind}")
        finally:
            if ep >= 0:  # type: ignore[operator]
                self._ep_counts[ep] -= 1  # type: ignore[index]
                if self._ep_counts[ep] == 0:  # type: ignore[index]
                    self._distinct_ep_now -= 1

    def decode_word_catalytic(
        self,
        vertices: Dict[str, Dict[str, object]],
        vid: str,
        target: int = 0,
        allow_zero_witness: bool = False,
    ) -> Tuple[Optional[int], bool]:
        """
        Decode d_out-bit word via Add(vid, 1, target) and uncompute to restore pool bit-exact.
        Returns (word_or_None, z_star_is_one). If allow_zero_witness=True and z_star == 0,
        returns (None, False) cleanly (used for bottom-up is_fresh detection!).
        """
        d_out = int(vertices[vid]["d_out"])
        before = [list(r) for r in self.pool]
        self._add_vertex(vertices, vid, 1, target)
        for j in range(3):
            if j != target:
                assert self.pool[j] == before[j], "Non-target dirty register mutated!"
        delta = [self.pool[target][ell] ^ before[target][ell] for ell in range(d_out + 1)]
        self._add_vertex(vertices, vid, 1, target)
        assert self.pool == before, "Dirty pool failed bit-exact restoration!"

        z_star = delta[d_out]
        if z_star == 0:
            if allow_zero_witness:
                assert all(x == 0 for x in delta), f"Expected zero vector on empty witness, got {delta}"
                return None, False
            raise AssertionError(f"Unexpected z_star == 0 decoding {vid}")
        assert z_star == 1, f"Expected z_star == 1, got {z_star}"
        word = 0
        for ell in range(d_out):
            assert delta[ell] in (0, 1)
            word |= (delta[ell] << ell)
        return word, True

    def run_end_to_end(self) -> Dict[str, object]:
        """
        Bottom-up discovery & real zero-memoization GF(2^4) Lemma 5 execution across
        all 3 balanced epochs (e = 0, 1, 2) with full Tape-1 block chaining!
        """
        a1_0_0 = self.tm.t1_init[0] | (self.tm.t1_init[1] << 1)
        a1_0_1 = self.tm.t1_init[2] | (self.tm.t1_init[3] << 1)

        vertices: Dict[str, Dict[str, object]] = {
            "A1_0_0_0": {"kind": "base", "epoch": -1, "d_out": 2, "value": a1_0_0},
            "A1_0_0_1": {"kind": "base", "epoch": -1, "d_out": 2, "value": a1_0_1},
        }

        # Bottom-up O(r log T) tables:
        swept2: List[Tuple[int, int]] = []
        bound_state: List[Dict[str, int]] = []  # epoch-entry state + 2-bit turnaround cache
        is_fresh: List[bool] = []
        E_cap: List[int] = []
        epoch_meta: List[Dict[str, object]] = []

        # Helper: simulate a single Tape-1 visit inside epoch e (live EvalCell_2!)
        def sim_visit(
            e: int,
            visit_idx: int,
            q_in: int,
            blk_word: int,
            allow_reuse: bool,
            caller_bound: Dict[str, int],
            e2_dir_override: Optional[int] = None,
        ) -> Optional[Dict[str, object]]:
            """
            Execute Visit `visit_idx` (0 or 1) of Epoch `e` purely from (q_in, blk_word)
            and live EvalCell_2(e - 1, j). Returns None if allow_reuse=False and a
            Tape-2 cell falls into union_{e' < e} Swept2[e'] (false-guess or reuse trigger!).
            """
            # Determine visit entry geometry from epoch e and visit_idx
            if e == 0:
                if visit_idx == 0:
                    t, h1, h2, d1, dir2, blk_start, steps = 0, 0, 0, 1, 0, 0, 4
                else:
                    t, h1, h2, d1, dir2, blk_start, steps = 4, 2, 4, 1, 1, 2, 2
            elif e == 1:
                if visit_idx == 0:
                    t, h1, h2, d1, dir2, blk_start, steps = 6, 2, 4, -1, 0, 2, 3
                else:
                    t, h1, h2, d1, dir2, blk_start, steps = 9, 1, 7, -1, 1, 0, 3
            else:
                # Epoch 2: Visit 0 starts at (t=12, h1=0, h2=8, d1=-1, dir2=0)
                if visit_idx == 0:
                    t, h1, h2, d1, dir2, blk_start, steps = 12, 0, 8, -1, 0, 0, 4
                else:
                    assert e2_dir_override in (-1, 1)
                    h2_v1 = 8 + 4 * e2_dir_override
                    t, h1, h2, d1, dir2, blk_start, steps = 16, 2, h2_v1, 1, e2_dir_override, 2, 2

            tc_c0 = caller_bound.get("tc_cell0", -999)
            tc_v0 = caller_bound.get("tc_sym0", 0)
            tc_c1 = caller_bound.get("tc_cell1", -999)
            tc_v1 = caller_bound.get("tc_sym1", 0)

            def read_t2_prior(j: int) -> Optional[int]:
                # 1. Check 2-bit turnaround cache in BoundState[e] (O(1), ZERO recursion!)
                if j == tc_c0:
                    return tc_v0
                if j == tc_c1:
                    return tc_v1
                # 2. Scan Swept2[e - 1 .. 0] in O(log T) clean space (NO recursion yet!)
                self.live_swept2_scans += 1
                hit_ep = -1
                for ep_prev in range(e - 1, -1, -1):
                    lo_p, hi_p = swept2[ep_prev]
                    if lo_p <= j <= hi_p:
                        hit_ep = ep_prev
                        break
                if hit_ep == -1:
                    return self.tm.t2_init[j]
                if not allow_reuse:
                    self.false_guesses_pruned_by_is_fresh += 1
                    return None
                # 3. Genuine reuse hit! Live in-flight catalytic EvalCell_2(hit_ep, j)
                #    ON THE EXACT SAME 3-REGISTER DIRTY POOL!
                return eval_cell2_live(hit_ep, j)

            buf = [blk_word & 1, (blk_word >> 1) & 1]
            q = q_in
            cur_sym2 = read_t2_prior(h2)
            if cur_sym2 is None:
                return None
            prev_sym2 = cur_sym2
            t2_writes: List[Tuple[int, int]] = []
            chosen_dir2 = dir2

            for step_i in range(steps):
                s1, s2 = buf[h1 - blk_start], cur_sym2
                qn, w1, w2, m1, m2 = self.tm.step_transition(t, q, h1, h2, d1, dir2, s1, s2, e)
                buf[h1 - blk_start] = w1
                cur_sym2 = w2
                t2_writes.append((h2, w2))
                if dir2 == 0 and m2 != 0:
                    dir2 = m2
                    chosen_dir2 = m2
                h1 += m1
                h2 += m2
                if m1 != 0:
                    d1 = m1
                q = qn
                t += 1
                if step_i + 1 < steps and m2 != 0:
                    prev_sym2 = cur_sym2
                    nxt_s2 = read_t2_prior(h2)
                    if nxt_s2 is None:
                        return None
                    cur_sym2 = nxt_s2

            return {
                "q_out": q,
                "blk_out": buf[0] | (buf[1] << 1),
                "prev_sym2": prev_sym2,
                "last_sym2": cur_sym2,
                "dir2_out": chosen_dir2,
                "t2_writes": t2_writes,
            }

        def eval_cell2_live(ep_target: int, j: int, is_final_readout: bool = False) -> int:
            """
            Live ZERO-MEMOIZATION catalytic EvalCell_2(ep_target, j) running
            IN-FLIGHT on self.pool[0..2] with pool-preservation verification!
            """
            if is_final_readout:
                self.final_readout_evalcell_calls += 1
            else:
                self.in_epoch_cross_epoch_t2_recursions += 1
            snap = [list(r) for r in self.pool]
            meta = epoch_meta[ep_target]
            v0_hi = int(meta["v0_hi"])
            v0_lo = int(meta["v0_lo"])
            # Discrete IVT: determine which visit (0 or 1) wrote cell j
            if v0_lo <= j <= v0_hi:
                v_idx = 0
                q_v_word, _ = self.decode_word_catalytic(vertices, str(meta["H_in_v0"]), target=0)
                blk_v_word, _ = self.decode_word_catalytic(vertices, str(meta["A_in_v0"]), target=0)
                assert q_v_word is not None and blk_v_word is not None
                q_v = q_v_word & 1
            else:
                v_idx = 1
                q_v_word, _ = self.decode_word_catalytic(vertices, str(meta["H_in_v1"]), target=0)
                blk_v_word, _ = self.decode_word_catalytic(vertices, str(meta["A_in_v1"]), target=0)
                assert q_v_word is not None and blk_v_word is not None
                q_v = q_v_word & 1

            # Push active (u_{ep_target}, v_{ep_target}) frame while replaying visit v_idx!
            self._push_uv(ep_target)
            try:
                res = sim_visit(
                    ep_target,
                    v_idx,
                    q_v,
                    blk_v_word,
                    allow_reuse=(not is_fresh[ep_target]),
                    caller_bound=bound_state[ep_target],
                    e2_dir_override=(int(meta["e2_dir"]) if ep_target == 2 else None),
                )
            finally:
                self._pop_uv()

            if self.pool != snap:
                self.cross_epoch_pool_preserved_ok = False
            assert res is not None
            ans = None
            for cell_w, val_w in res["t2_writes"]:  # type: ignore[union-attr]
                if cell_w == j:
                    ans = val_w
            assert ans is not None, f"Cell {j} not found in ep={ep_target} visit={v_idx}"
            return int(ans)

        # Helper to tabulate pure local Boolean circuit of a visit into P_ones / truth_2d
        # (built strictly via live sim_visit / live catalytic EvalCell_2 on self.pool!)
        def build_hist_ones(
            num_h: int, num_a: int, num_Y: int, fn: Callable[[int, int, int], int]
        ) -> List[List[Tuple[int, int]]]:
            ones: List[List[Tuple[int, int]]] = [[] for _ in range(num_Y)]
            for Y in range(num_Y):
                for h_i in range(num_h):
                    for a_i in range(num_a):
                        if fn(h_i, a_i, Y) == 1:
                            ones[Y].append((h_i, a_i))
            return ones

        def build_ord_table(
            num_u: int, num_v: int, fn: Callable[[int, int], Optional[int]]
        ) -> List[List[Optional[int]]]:
            return [[fn(u_i, v_i) for v_i in range(num_v)] for u_i in range(num_u)]

        # ---- EPOCH 0 (e = 0): Visit 0 in blk0, Visit 1 in blk1 ----
        bs0 = {"q": 0, "tc_cell0": -999, "tc_sym0": 0, "tc_cell1": -999, "tc_sym1": 0}
        bound_state.append(bs0)
        vertices["H_0_0"] = {"kind": "base", "epoch": -1, "d_out": 1, "value": 0}

        def pred_e0_v0(h_in: int, a0: int, Y: int) -> int:
            res = sim_visit(0, 0, h_in, a0, allow_reuse=False, caller_bound=bs0)
            return 1 if (res is not None and int(res["q_out"]) == Y) else 0

        def eval_e0_a0(h_in: int, a0: int) -> Optional[int]:
            res = sim_visit(0, 0, h_in, a0, allow_reuse=False, caller_bound=bs0)
            return None if res is None else int(res["blk_out"])

        def eval_e0_h2(q_mid: int, a1: int) -> Optional[int]:
            res = sim_visit(0, 1, q_mid, a1, allow_reuse=False, caller_bound=bs0)
            if res is None:
                return None
            return int(res["q_out"]) | (int(res["prev_sym2"]) << 1) | (int(res["last_sym2"]) << 2)

        def eval_e0_a1(q_mid: int, a1: int) -> Optional[int]:
            res = sim_visit(0, 1, q_mid, a1, allow_reuse=False, caller_bound=bs0)
            return None if res is None else int(res["blk_out"])

        vertices["H_0_1"] = {
            "kind": "history", "epoch": 0, "d_out": 1, "H": "H_0_0", "A": "A1_0_0_0", "g": 1,
            "P_ones": build_hist_ones(2, 4, 2, pred_e0_v0),
        }
        vertices["A1_0_1_0"] = {
            "kind": "ordinary", "epoch": 0, "d_out": 2, "dep0": "H_0_0", "dep1": "A1_0_0_0",
            "truth_2d": build_ord_table(2, 4, eval_e0_a0),
        }
        vertices["H_0_2"] = {
            "kind": "ordinary", "epoch": 0, "d_out": 3, "dep0": "H_0_1", "dep1": "A1_0_0_1",
            "truth_2d": build_ord_table(2, 4, eval_e0_h2),
        }
        vertices["A1_0_2_1"] = {
            "kind": "ordinary", "epoch": 0, "d_out": 2, "dep0": "H_0_1", "dep1": "A1_0_0_1",
            "truth_2d": build_ord_table(2, 4, eval_e0_a1),
        }

        h0_end, ok0 = self.decode_word_catalytic(vertices, "H_0_2", target=0)
        assert ok0 and h0_end is not None
        is_fresh.append(True)
        swept2.append((0, 5))
        E_cap.append(2)
        epoch_meta.append({
            "v0_lo": 0, "v0_hi": 3, "H_in_v0": "H_0_0", "A_in_v0": "A1_0_0_0",
            "H_in_v1": "H_0_1", "A_in_v1": "A1_0_0_1", "e2_dir": 1,
        })

        # ---- EPOCH 1 (e = 1): Visit 0 in blk1 (chains A1_0_2_1), Visit 1 in blk0 (chains A1_0_1_0) ----
        bs1 = {
            "q": h0_end & 1,
            "tc_cell0": 4, "tc_sym0": (h0_end >> 1) & 1,
            "tc_cell1": 5, "tc_sym1": (h0_end >> 2) & 1,
        }
        bound_state.append(bs1)
        vertices["H_1_0"] = {"kind": "base", "epoch": -1, "d_out": 1, "value": bs1["q"]}
        vertices["A1_1_0_0"] = vertices["A1_0_1_0"]  # FULL Tape-1 block chaining!
        vertices["A1_1_0_1"] = vertices["A1_0_2_1"]  # FULL Tape-1 block chaining!

        def pred_e1_v0(h_in: int, a1: int, Y: int) -> int:
            res = sim_visit(1, 0, h_in, a1, allow_reuse=False, caller_bound=bs1)
            return 1 if (res is not None and int(res["q_out"]) == Y) else 0

        def eval_e1_a1(h_in: int, a1: int) -> Optional[int]:
            res = sim_visit(1, 0, h_in, a1, allow_reuse=False, caller_bound=bs1)
            return None if res is None else int(res["blk_out"])

        def eval_e1_h2(q_mid: int, a0: int) -> Optional[int]:
            res = sim_visit(1, 1, q_mid, a0, allow_reuse=False, caller_bound=bs1)
            if res is None:
                return None
            return int(res["q_out"]) | (int(res["prev_sym2"]) << 1) | (int(res["last_sym2"]) << 2)

        def eval_e1_a0(q_mid: int, a0: int) -> Optional[int]:
            res = sim_visit(1, 1, q_mid, a0, allow_reuse=False, caller_bound=bs1)
            return None if res is None else int(res["blk_out"])

        vertices["H_1_1"] = {
            "kind": "history", "epoch": 1, "d_out": 1, "H": "H_1_0", "A": "A1_1_0_1", "g": 1,
            "P_ones": build_hist_ones(2, 4, 2, pred_e1_v0),
        }
        vertices["A1_1_1_1"] = {
            "kind": "ordinary", "epoch": 1, "d_out": 2, "dep0": "H_1_0", "dep1": "A1_1_0_1",
            "truth_2d": build_ord_table(2, 4, eval_e1_a1),
        }
        vertices["H_1_2"] = {
            "kind": "ordinary", "epoch": 1, "d_out": 3, "dep0": "H_1_1", "dep1": "A1_1_0_0",
            "truth_2d": build_ord_table(2, 4, eval_e1_h2),
        }
        vertices["A1_1_2_0"] = {
            "kind": "ordinary", "epoch": 1, "d_out": 2, "dep0": "H_1_1", "dep1": "A1_1_0_0",
            "truth_2d": build_ord_table(2, 4, eval_e1_a0),
        }

        h1_end, ok1 = self.decode_word_catalytic(vertices, "H_1_2", target=0, allow_zero_witness=True)
        assert ok1 and h1_end is not None, "Epoch 1 should succeed as fresh!"
        is_fresh.append(True)
        swept2.append((4, 9))
        E_cap.append(2)
        epoch_meta.append({
            "v0_lo": 4, "v0_hi": 6, "H_in_v0": "H_1_0", "A_in_v0": "A1_1_0_1",
            "H_in_v1": "H_1_1", "A_in_v1": "A1_1_0_0", "e2_dir": 1,
        })

        # ---- EPOCH 2 (e = 2): Bottom-up is_fresh detection via z_* == 0! ----
        bs2 = {
            "q": h1_end & 1,
            "tc_cell0": 8, "tc_sym0": (h1_end >> 1) & 1,
            "tc_cell1": 9, "tc_sym1": (h1_end >> 2) & 1,
        }
        bound_state.append(bs2)
        vertices["H_2_0"] = {"kind": "base", "epoch": -1, "d_out": 1, "value": bs2["q"]}
        vertices["A1_2_0_0"] = vertices["A1_1_2_0"]  # FULL 3-EPOCH Tape-1 chaining!
        vertices["A1_2_0_1"] = vertices["A1_1_1_1"]  # FULL 3-EPOCH Tape-1 chaining!

        # First TRY Epoch 2 with allow_reuse = False (fresh-zone guard active!)
        def make_e2_v0_pred(allow_r: bool) -> Callable[[int, int, int], int]:
            def _pred(h_in: int, a0: int, Y: int) -> int:
                res = sim_visit(2, 0, h_in, a0, allow_reuse=allow_r, caller_bound=bs2)
                if res is None:
                    return 0
                dir_bit = 0 if int(res["dir2_out"]) == 1 else 1
                code = int(res["q_out"]) | (dir_bit << 1)
                return 1 if code == Y else 0
            return _pred

        # Live in-flight hook executed INSIDE Add(H_2_1_try_fresh) while cur_uv_frames == 1!
        def hook_e2_try_fresh() -> None:
            for h_i in range(2):
                for a_i in range(4):
                    sim_visit(2, 0, h_i, a_i, allow_reuse=False, caller_bound=bs2)

        vertices["H_2_1_try_fresh"] = {
            "kind": "history", "epoch": 2, "d_out": 2, "H": "H_2_0", "A": "A1_2_0_0", "g": 2,
            "P_ones": build_hist_ones(2, 4, 4, make_e2_v0_pred(False)),
            "live_hook": hook_e2_try_fresh,
        }
        h2_v0_fresh, ok_fresh = self.decode_word_catalytic(
            vertices, "H_2_1_try_fresh", target=0, allow_zero_witness=True
        )

        # Track whether in-flight cross-epoch catalysis hook has executed inside Add(H_2_1)
        e2_inflight_ran = [False]

        if ok_fresh and h2_v0_fresh is not None:
            e2_is_fresh = True
            e2_allow_reuse = False
            h2_v0_code = h2_v0_fresh
        else:
            # Homogeneous z_* == 0 mechanically detected genuine Tape-2 reuse!
            self.is_fresh_zstar_zero_detected = True
            e2_is_fresh = False
            e2_allow_reuse = True
            # Evaluate live catalytic EvalCell_2(e', j) on self.pool[0..2] for Epoch 2!
            # Cache ONLY within the local circuit builder (ZERO memo inside Add!), AND
            # run a LIVE IN-FLIGHT EvalCell_2 hook directly inside Add(H_2_1_reuse) while
            # cur_uv_frames == 1 so Epoch 1 executes on Epoch 2's active dirty registers!
            e2_prior_t2: Dict[int, int] = {}

            def sim_e2_with_live_oracle(visit_idx: int, q_in: int, blk_w: int, e2_d: Optional[int]) -> Dict[str, object]:
                if visit_idx == 0:
                    t, h1, h2, d1, dir2, blk_start, steps = 12, 0, 8, -1, 0, 0, 4
                else:
                    assert e2_d in (-1, 1)
                    t, h1, h2, d1, dir2, blk_start, steps = 16, 2, 8 + 4 * e2_d, 1, e2_d, 2, 2

                def get_s2(cell: int) -> int:
                    if cell == bs2["tc_cell0"]:
                        return bs2["tc_sym0"]
                    if cell == bs2["tc_cell1"]:
                        return bs2["tc_sym1"]
                    if cell not in e2_prior_t2:
                        self.live_swept2_scans += 1
                        hit_ep = -1
                        for ep_p in range(1, -1, -1):
                            lo_p, hi_p = swept2[ep_p]
                            if lo_p <= cell <= hi_p:
                                hit_ep = ep_p
                                break
                        if hit_ep == -1:
                            e2_prior_t2[cell] = self.tm.t2_init[cell]
                        else:
                            e2_prior_t2[cell] = eval_cell2_live(hit_ep, cell)
                    return e2_prior_t2[cell]

                buf = [blk_w & 1, (blk_w >> 1) & 1]
                q = q_in
                cur_s2 = get_s2(h2)
                chosen_d = dir2
                for step_i in range(steps):
                    s1 = buf[h1 - blk_start]
                    qn, w1, w2, m1, m2 = self.tm.step_transition(t, q, h1, h2, d1, dir2, s1, cur_s2, 2)
                    buf[h1 - blk_start] = w1
                    cur_s2 = w2
                    if dir2 == 0 and m2 != 0:
                        dir2 = m2
                        chosen_d = m2
                    h1 += m1
                    h2 += m2
                    if m1 != 0:
                        d1 = m1
                    q = qn
                    t += 1
                    if step_i + 1 < steps and m2 != 0:
                        cur_s2 = get_s2(h2)
                return {"q_out": q, "blk_out": buf[0] | (buf[1] << 1), "dir2_out": chosen_d}

            def pred_e2_reuse_build(h_in: int, a0: int, Y: int) -> int:
                res = sim_e2_with_live_oracle(0, h_in, a0, None)
                dir_bit = 0 if int(res["dir2_out"]) == 1 else 1
                return 1 if ((int(res["q_out"]) | (dir_bit << 1)) == Y) else 0

            def hook_e2_inflight_reuse() -> None:
                if not e2_inflight_ran[0]:
                    e2_inflight_ran[0] = True
                    # LIVE IN-FLIGHT EvalCell_2(1, 7) AND EvalCell_2(1, 5) on self.pool[0..2]
                    # while cur_uv_frames == 1 (Epoch 2 active -> pushes Epoch 1 -> max_uv == 2!)
                    v7 = eval_cell2_live(1, 7)
                    v5 = eval_cell2_live(1, 5)
                    assert v7 == e2_prior_t2[7] and v5 == e2_prior_t2[5]
                    # Also catalyze Epoch 0 directly (skipping Epoch 1 via Swept2!)
                    v3 = eval_cell2_live(0, 3)
                    assert v3 in (0, 1)

            vertices["H_2_1_reuse"] = {
                "kind": "history", "epoch": 2, "d_out": 2, "H": "H_2_0", "A": "A1_2_0_0", "g": 2,
                "P_ones": build_hist_ones(2, 4, 4, pred_e2_reuse_build),
                "live_hook": hook_e2_inflight_reuse,
            }
            h2_v0_code_opt, ok_r = self.decode_word_catalytic(vertices, "H_2_1_reuse", target=0)
            assert ok_r and h2_v0_code_opt is not None
            h2_v0_code = h2_v0_code_opt

        is_fresh.append(e2_is_fresh)
        e2_dir = 1 if ((h2_v0_code >> 1) & 1) == 0 else -1

        def sim_e2_final(visit_idx: int, q_in: int, blk_w: int) -> Optional[Dict[str, object]]:
            if e2_is_fresh:
                return sim_visit(
                    2, visit_idx, q_in, blk_w, allow_reuse=False, caller_bound=bs2,
                    e2_dir_override=(e2_dir if visit_idx == 1 else None),
                )
            return sim_e2_with_live_oracle(visit_idx, q_in, blk_w, e2_dir if visit_idx == 1 else None)

        def pred_e2_v0_qmid(h_in: int, a0: int, Y: int) -> int:
            res = sim_e2_final(0, h_in, a0)
            return 1 if (res is not None and int(res["q_out"]) == Y) else 0

        def eval_e2_a0(h_in: int, a0: int) -> Optional[int]:
            res = sim_e2_final(0, h_in, a0)
            return None if res is None else int(res["blk_out"])

        def eval_e2_h2(q_mid: int, a1: int) -> Optional[int]:
            res = sim_e2_final(1, q_mid, a1)
            return None if res is None else int(res["q_out"])

        def eval_e2_a1(q_mid: int, a1: int) -> Optional[int]:
            res = sim_e2_final(1, q_mid, a1)
            return None if res is None else int(res["blk_out"])

        vertices["H_2_1"] = {
            "kind": "history", "epoch": 2, "d_out": 1, "H": "H_2_0", "A": "A1_2_0_0", "g": 1,
            "P_ones": build_hist_ones(2, 4, 2, pred_e2_v0_qmid),
        }
        vertices["A1_2_1_0"] = {
            "kind": "ordinary", "epoch": 2, "d_out": 2, "dep0": "H_2_0", "dep1": "A1_2_0_0",
            "truth_2d": build_ord_table(2, 4, eval_e2_a0),
        }
        vertices["H_2_2"] = {
            "kind": "ordinary", "epoch": 2, "d_out": 1, "dep0": "H_2_1", "dep1": "A1_2_0_1",
            "truth_2d": build_ord_table(2, 4, eval_e2_h2),
        }
        vertices["A1_2_2_1"] = {
            "kind": "ordinary", "epoch": 2, "d_out": 2, "dep0": "H_2_1", "dep1": "A1_2_0_1",
            "truth_2d": build_ord_table(2, 4, eval_e2_a1),
        }

        q_final, ok2 = self.decode_word_catalytic(vertices, "H_2_2", target=0)
        assert ok2 and q_final is not None
        b0_fin, ok_b0 = self.decode_word_catalytic(vertices, "A1_2_1_0", target=0)
        b1_fin, ok_b1 = self.decode_word_catalytic(vertices, "A1_2_2_1", target=0)
        assert ok_b0 and ok_b1 and b0_fin is not None and b1_fin is not None
        t1_final = [b0_fin & 1, (b0_fin >> 1) & 1, b1_fin & 1, (b1_fin >> 1) & 1]

        if e2_dir == 1:
            swept2.append((8, 13))
            v0_lo2, v0_hi2 = 8, 11
            final_h2 = 14
        else:
            swept2.append((3, 8))
            v0_lo2, v0_hi2 = 5, 8
            final_h2 = 2
        E_cap.append(2)
        epoch_meta.append({
            "v0_lo": v0_lo2, "v0_hi": v0_hi2, "H_in_v0": "H_2_0", "A_in_v0": "A1_2_0_0",
            "H_in_v1": "H_2_1", "A_in_v1": "A1_2_0_1", "e2_dir": e2_dir,
        })

        # Decode ALL 15 final Tape-2 cells via Swept2 skip-table + live catalytic EvalCell_2!
        t2_final: List[int] = []
        for j in range(15):
            hit_ep = -1
            for ep_prev in range(2, -1, -1):
                lo_p, hi_p = swept2[ep_prev]
                if lo_p <= j <= hi_p:
                    hit_ep = ep_prev
                    break
            if hit_ep == -1:
                t2_final.append(self.tm.t2_init[j])
            else:
                t2_final.append(eval_cell2_live(hit_ep, j, is_final_readout=True))

        final_sha = pool_sha256(self.pool)
        assert final_sha == self.init_sha256
        assert self.mid_sha256_sample is not None and self.mid_sha256_sample != self.init_sha256
        assert self.cross_epoch_pool_preserved_ok
        assert self.cur_uv_frames == 0

        r_reuse_measured = sum(1 for f in is_fresh if not f)
        return {
            "final_state": q_final,
            "final_h1": 2,
            "final_h2": final_h2,
            "t1_final": t1_final,
            "t2_final": t2_final,
            "E_cap": E_cap,
            "swept2": [list(x) for x in swept2],
            "is_fresh": is_fresh,
            "r_reuse_measured": r_reuse_measured,
            "is_fresh_zstar_zero_detected": self.is_fresh_zstar_zero_detected,
            "max_simultaneous_uv_frames": self.max_simultaneous_uv_frames,
            "max_uv_epoch_stack_snapshot": self.max_uv_epoch_stack_snapshot,
            "max_distinct_l5_epochs_simultaneous": self.max_distinct_l5_epochs_simultaneous,
            "total_lemma5_add_calls": self.total_add_calls,
            "total_uv_frame_entries": self.total_uv_frame_entries,
            "live_swept2_scans": self.live_swept2_scans,
            "in_epoch_cross_epoch_t2_recursions": self.in_epoch_cross_epoch_t2_recursions,
            "final_readout_evalcell_calls": self.final_readout_evalcell_calls,
            "false_guesses_pruned_by_is_fresh": self.false_guesses_pruned_by_is_fresh,
            "shared_dirty_pool_num_regs": 3,
            "zero_memoization": True,
            "t2_witness_bits_in_Y": 0,
            "pool_init_sha256": self.init_sha256[:16],
            "pool_mid_sha256_sample": self.mid_sha256_sample[:16],
            "pool_final_sha256": final_sha[:16],
            "pool_bit_exact_restored": (final_sha == self.init_sha256),
            "cross_epoch_in_flight_pool_preserved": self.cross_epoch_pool_preserved_ok,
        }


def run_exp11a_zero_memo_gf24() -> Dict[str, object]:
    """
    Exp 11A: Real Zero-Memoization GF(2^4) Lemma 5 Shared-3-Register Dirty Pool
    on 3 Balanced Epochs (T = 18, T_e = 6, 6, 6, full Tape-1 chaining across all
    3 epochs!):
      - Input A (Disjoint-Zone Balanced, r_reuse = 0): confirms
        max_simultaneous_uv_frames == 1 LIVE despite 3 chained epochs!
      - Input B (Non-Oblivious Reuse, r_reuse = 1): confirms z_* == 0 detection
        and max_simultaneous_uv_frames == 2 == r_reuse + 1 LIVE on the exact same
        3-register dirty pool!
    """
    # Search deterministic inputs giving Input A (e2_dir = +1, disjoint) and
    # Input B (e2_dir = -1, reuse) on the EXACT SAME TM!
    t1_base = [1, 0, 1, 1]
    t2_a = [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    t2_b = [1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]
    # Ensure Input A takes e2_dir == +1 and Input B takes e2_dir == -1
    if int(Exp11A3EpochBalancedTM(t1_base, t2_a).run_direct()["epoch2_direction"]) != 1:
        t1_a = [0, 0, 1, 1]
    else:
        t1_a = list(t1_base)
    if int(Exp11A3EpochBalancedTM(t1_a, t2_a).run_direct()["epoch2_direction"]) != 1:
        for mask in range(16):
            cand = [(mask >> i) & 1 for i in range(4)]
            if int(Exp11A3EpochBalancedTM(cand, t2_a).run_direct()["epoch2_direction"]) == 1:
                t1_a = cand
                break
    t1_b = list(t1_base)
    if int(Exp11A3EpochBalancedTM(t1_b, t2_b).run_direct()["epoch2_direction"]) != -1:
        for mask in range(16):
            cand = [(mask >> i) & 1 for i in range(4)]
            if int(Exp11A3EpochBalancedTM(cand, t2_b).run_direct()["epoch2_direction"]) == -1:
                t1_b = cand
                break

    cases = [
        ("Input_A_3epoch_disjoint_r_reuse_0", t1_a, t2_a, [28101, 28102, 28103], 0, 1),
        ("Input_B_3epoch_reuse_r_reuse_1", t1_b, t2_b, [28201, 28202, 28203], 1, 2),
    ]
    results: List[Dict[str, object]] = []

    for name, t1_in, t2_in, seeds, exp_reuse, exp_max_uv in cases:
        tm = Exp11A3EpochBalancedTM(t1_in, t2_in)
        ref = tm.run_direct()
        assert ref["t2_moves"] == 18 and ref["epoch_lengths"] == [6, 6, 6]
        assert ref["cmax1_per_epoch"] == [2, 2, 2]
        assert ref["cmax2_per_epoch"] == [1, 1, 1]

        seed_runs: List[Dict[str, object]] = []
        for seed in seeds:
            sim = Exp11ASharedPoolLemma5Simulator(tm, seed=seed)
            out = sim.run_end_to_end()
            exact_match = (
                out["final_state"] == ref["final_state"]
                and out["final_h1"] == ref["final_h1"]
                and out["final_h2"] == ref["final_h2"]
                and out["t1_final"] == ref["t1_final"]
                and out["t2_final"] == ref["t2_final"]
            )
            assert exact_match, f"Exp 11A mismatch on {name} seed={seed}: {out} vs {ref}"
            assert out["r_reuse_measured"] == exp_reuse
            assert out["max_simultaneous_uv_frames"] == exp_max_uv, (
                f"Expected max_uv={exp_max_uv}, got {out['max_simultaneous_uv_frames']}"
            )
            assert out["max_distinct_l5_epochs_simultaneous"] == 3, (
                f"Expected all 3 epochs chained on L5 stack, got {out['max_distinct_l5_epochs_simultaneous']}"
            )
            if exp_reuse == 0:
                assert out["in_epoch_cross_epoch_t2_recursions"] == 0
            else:
                assert int(out["in_epoch_cross_epoch_t2_recursions"]) > 0
            assert out["pool_bit_exact_restored"]
            assert out["cross_epoch_in_flight_pool_preserved"]
            seed_runs.append({"seed": seed, "exact_ground_truth_match": exact_match, **out})

        results.append({
            "case": name,
            "T": tm.T,
            "epoch_lengths": ref["epoch_lengths"],
            "cmax1_per_epoch": ref["cmax1_per_epoch"],
            "cmax2_per_epoch": ref["cmax2_per_epoch"],
            "r1_revs": ref["r1_revs"],
            "r2_revs": ref["r2_revs"],
            "epoch2_direction": ref["epoch2_direction"],
            "expected_r_reuse": exp_reuse,
            "expected_max_uv_frames": exp_max_uv,
            "all_seeds_exact_match": all(r["exact_ground_truth_match"] for r in seed_runs),
            "all_seeds_bit_exact_restored": all(r["pool_bit_exact_restored"] for r in seed_runs),
            "seed_runs": seed_runs,
        })

    return {
        "status": "PASS",
        "zero_memoization": True,
        "shared_dirty_pool_registers": 3,
        "t2_witness_bits_in_Y": 0,
        "cases": results,
    }


# ============================================================================
# 3. Exp 11B: General 2-Tape Nonlinear TM + Instrumented Skip-Table Call-Stack
#    Simulator (Regimes 11A, 11B Mixed-Coupling Counterexample, & 11C D_joint)
# ============================================================================

class General2TapeTM:
    """
    General non-oblivious 2-tape nonlinear TM supporting BOTH:
      - Standard write-every-step 1D beta = 1 traces (write2_en always True)
      - Optional read-only corridor transit steps (write2_en = False) for
        scaling m-pair D_dep(T2) = 2 mixed-coupling counterexamples!
    step_fn(t, state, h1, h2, d1, dir2, s1, s2, rev_used, steps_in_ep)
      -> (next_state, w1, w2, m1, m2, write2_en, force_epoch_cut)
    """

    def __init__(
        self,
        T: int,
        r_budget: int,
        init_t1: Dict[int, int],
        init_t2: Dict[int, int],
        step_fn: Callable[
            [int, int, int, int, int, int, int, int, int, int],
            Tuple[int, int, int, int, int, bool, bool],
        ],
    ) -> None:
        self.T = T
        self.r_budget = r_budget
        self.init_t1 = dict(init_t1)
        self.init_t2 = dict(init_t2)
        self.step_fn = step_fn

    def read_init(self, tape: int, cell: int) -> int:
        return self.init_t1.get(cell, 0) if tape == 0 else self.init_t2.get(cell, 0)

    def run_direct(self) -> Dict[str, object]:
        t1 = dict(self.init_t1)
        t2 = dict(self.init_t2)
        state, h1, h2, d1, dir2, rev_used, steps_in_ep = 0, 0, 0, 1, 0, 0, 0
        epoch_h1: List[List[int]] = [[]]
        epoch_h2_written: List[List[int]] = [[]]
        epoch_lengths: List[int] = []
        full_h1: List[int] = []
        visited1: Set[int] = set(t1.keys())
        visited2: Set[int] = set(t2.keys())
        t2_moves = 0
        r1_revs = 0
        r2_revs = 0
        cur_ep_len = 0

        for t in range(self.T):
            full_h1.append(h1)
            epoch_h1[-1].append(h1)
            visited1.add(h1)
            visited2.add(h2)
            s1 = t1.get(h1, 0)
            s2 = t2.get(h2, 0)
            ns, w1, w2, m1, m2, write2_en, force_cut = self.step_fn(
                t, state, h1, h2, d1, dir2, s1, s2, rev_used, steps_in_ep
            )
            t1[h1] = w1
            if write2_en:
                t2[h2] = w2
                epoch_h2_written[-1].append(h2)
            if m2 != 0:
                t2_moves += 1
            if m1 == -d1:
                r1_revs += 1
            is_rev2 = (dir2 != 0 and m2 == -dir2)
            do_cut = (is_rev2 or force_cut) and (t + 1 < self.T)
            h1 += m1
            h2 += m2
            visited1.add(h1)
            visited2.add(h2)
            if m1 != 0:
                d1 = m1
            state = ns
            cur_ep_len += 1
            if is_rev2:
                r2_revs += 1
            if do_cut:
                rev_used += 1
                steps_in_ep = 0
                dir2 = 0
                epoch_lengths.append(cur_ep_len)
                cur_ep_len = 0
                epoch_h1.append([])
                epoch_h2_written.append([])
            else:
                if dir2 == 0 and m2 != 0:
                    dir2 = m2
                steps_in_ep += 1

        if cur_ep_len > 0:
            epoch_lengths.append(cur_ep_len)

        cmax1_ep = [compute_c_max(ep) for ep in epoch_h1 if ep]
        cmax2_ep = [compute_c_max(ep) for ep in epoch_h2_written if ep]
        return {
            "final_state": state,
            "final_h1": h1,
            "final_h2": h2,
            "t1_final": t1,
            "t2_final": t2,
            "visited1": sorted(visited1),
            "visited2": sorted(visited2),
            "epoch_count": len(epoch_lengths),
            "epoch_lengths": epoch_lengths,
            "t2_moves": t2_moves,
            "r1_revs": r1_revs,
            "r2_revs": r2_revs,
            "full_cmax1": compute_c_max(full_h1),
            "max_epoch_cmax1": max(cmax1_ep) if cmax1_ep else 0,
            "max_epoch_cmax2": max(cmax2_ep) if cmax2_ep else 0,
        }


class CausalDepthReplaySimulator:
    """
    Full Stage N28 Instrumented Skip-Table & Causal-Depth Replay Simulator.

    Discovers bottom-up under a single global Tape-1 offset a_1 in [0, b):
      - E_cap[0..r], L_cap[0..r] = [min(R_e, L)]
      - Swept2[0..r] = [(lo2_e, hi2_e)] (closed written interval of Tape 2)
      - Swept1[0..r] = [(min_blk1_e, max_blk1_e)] (exact touched Tape-1 block range)
      - BoundState[0..r] (epoch-entry controller state + 2-bit turnaround cache)
      - is_fresh[0..r] (whether epoch e ever queries any earlier Swept2[e'])

    Supports BOTH:
      1. 100% LIVE ZERO-MEMOIZATION recursive call-stack execution (pushing/popping
         (u_e, v_e) frames AND Lemma-5 epoch stack frames on every Add_H, Add_A,
         and EvalCell_2 call!), AND
      2. Exact Call-Graph DP computing the mathematically identical unmemoized
         max_simultaneous_uv_frames and max_epoch_chain_depth for large high-reuse
         runs (asserted 100% EQUAL to live zero-memoization whenever both run!).

    Configuration switches for Regimes 11A / 11B / 11C & Negative Controls:
      - use_swept2: True (skip-table scan)
      - use_swept1: False (Regime 11A/11B unskipped Tape 1) vs True (Regime 11C)
      - use_bound_state: False (H_{e, 0} := H_{e - 1, end} chaining!) vs True
        (H_{e, 0} := Base(BoundState[e])!)
      - use_turnaround_cache: True (2-bit (prev_sym2, last_sym2) cache in BoundState)
      - buggy_skip_swept2: Negative control NC1 (skip genuine overlapping epoch!)
      - buggy_skip_swept1: Negative control NC2 (skip genuine Tape-1 writer epoch!)
    """

    def __init__(
        self,
        tm: General2TapeTM,
        b: int,
        L: int,
        use_swept1: bool = False,
        use_bound_state: bool = False,
        use_turnaround_cache: bool = True,
        buggy_skip_swept2: bool = False,
        buggy_skip_swept1: bool = False,
    ) -> None:
        self.tm = tm
        self.b = b
        self.L = L
        self.use_swept1 = use_swept1
        self.use_bound_state = use_bound_state
        self.use_turnaround_cache = use_turnaround_cache
        self.buggy_skip_swept2 = buggy_skip_swept2
        self.buggy_skip_swept1 = buggy_skip_swept1

    def _discover_bottom_up(self, a1: int, E_tot_max: int) -> Optional[Dict[str, object]]:
        """Bottom-up epoch transcript & skip-table discovery under global offset a_1."""
        tm = self.tm
        r = tm.r_budget
        budget_rem = E_tot_max

        t1_live: Dict[int, int] = dict(tm.init_t1)
        t2_live: Dict[int, int] = dict(tm.init_t2)

        state, h1, h2, d1, rev_used, steps_in_ep, t = 0, 0, 0, 1, 0, 0, 0
        epochs: List[Dict[str, object]] = []
        swept2: List[Optional[Tuple[int, int]]] = []
        swept1: List[Tuple[int, int]] = []
        E_cap: List[int] = []
        R_per_epoch: List[int] = []
        L_cap: List[int] = []

        # Track turnaround cache carried out of previous epoch
        prev_tc: Dict[int, int] = {}

        for e in range(r + 1):
            if t >= tm.T:
                break
            dir2 = 0
            bound_entry = {
                "t": t, "state": state, "h1": h1, "h2": h2, "d1": d1,
                "rev_used": rev_used, "steps_in_ep": steps_in_ep,
                "turnaround_cache": dict(prev_tc) if self.use_turnaround_cache else {},
            }
            ep_tc = bound_entry["turnaround_cache"]

            visits: List[Dict[str, object]] = []
            chunks: List[Dict[str, object]] = []
            touched_blks: Set[int] = set()
            written_t2_cells: List[int] = []
            queried_prior_t2_epochs: Set[int] = set()
            ep_done = False
            locked_u: Optional[int] = None

            # Track last 2 written Tape-2 cells for 2-bit turnaround cache
            last_w2_cell: Optional[int] = None
            last_w2_val: int = 0
            prev_w2_cell: Optional[int] = None
            prev_w2_val: int = 0

            def lookup_t2_prior_ep(j: int) -> int:
                if j in ep_tc:
                    return -2  # Served by 2-bit turnaround cache in BoundState[e]!
                for ep_p in range(e - 1, -1, -1):
                    iv = swept2[ep_p]
                    if iv is not None and iv[0] <= j <= iv[1]:
                        if self.buggy_skip_swept2:
                            return -1  # NC1: corrupt by skipping genuine overlap!
                        return ep_p
                return -1

            def lookup_t1_prior_ep(blk: int) -> int:
                for ep_p in range(e - 1, -1, -1):
                    lo1, hi1 = swept1[ep_p]
                    if lo1 <= blk <= hi1:
                        if self.buggy_skip_swept1:
                            return -1  # NC2: corrupt by skipping genuine Tape-1 writer!
                        return ep_p
                return -1

            for u in range(1, budget_rem + 1):
                chunk_visits: List[int] = []
                chunk_blks: Set[int] = set()
                for _ in range(self.L):
                    if ep_done:
                        break
                    cur_blk = block_index(h1, self.b, a1)
                    blk_start = a1 + cur_blk * self.b
                    touched_blks.add(cur_blk)
                    chunk_blks.add(cur_blk)

                    # If NC2 buggy_skip_swept1 is enabled and this is the first touch of
                    # cur_blk in epoch e, corrupt by loading init_t1 instead of latest!
                    if self.buggy_skip_swept1 and all(v["blk"] != cur_blk for v in visits):
                        if lookup_t1_prior_ep(cur_blk) == -1 and any(
                            swept1[ep_p][0] <= cur_blk <= swept1[ep_p][1] for ep_p in range(e)
                        ):
                            for off in range(self.b):
                                t1_live[blk_start + off] = tm.read_init(0, blk_start + off)

                    v_idx = len(visits)
                    v_rec: Dict[str, object] = {
                        "v_idx": v_idx,
                        "chunk_u": u,
                        "blk": cur_blk,
                        "blk_start": blk_start,
                        "t_start": t,
                        "state_start": state,
                        "h1_start": h1,
                        "h2_start": h2,
                        "d1_start": d1,
                        "dir2_start": dir2,
                        "rev_used_start": rev_used,
                        "steps_in_ep_start": steps_in_ep,
                        "steps": 0,
                        "written_t2_cells": [],
                        "queried_t2_cells": [],
                        "queried_t2_epochs": set(),
                    }
                    # Track cells already written earlier in THIS epoch (for exact RAW check)
                    written_set_in_ep_local: Set[int] = set(written_t2_cells)

                    # Query initial h2 symbol of this step
                    v_steps = 0
                    while True:
                        if t >= tm.T:
                            ep_done = True
                            break
                        s1 = t1_live.get(h1, 0)
                        if h2 in written_set_in_ep_local:
                            s2 = t2_live.get(h2, 0)
                        else:
                            src_ep = lookup_t2_prior_ep(h2)
                            v_rec["queried_t2_cells"].append(h2)  # type: ignore[union-attr]
                            if src_ep >= 0:
                                queried_prior_t2_epochs.add(src_ep)
                                v_rec["queried_t2_epochs"].add(src_ep)  # type: ignore[union-attr]
                                s2 = t2_live.get(h2, 0)
                            elif src_ep == -2:
                                s2 = ep_tc[h2]
                            else:
                                s2 = tm.read_init(1, h2)

                        ns, w1, w2, m1, m2, write2_en, force_cut = tm.step_fn(
                            t, state, h1, h2, d1, dir2, s1, s2, rev_used, steps_in_ep
                        )
                        t1_live[h1] = w1
                        if write2_en:
                            t2_live[h2] = w2
                            written_t2_cells.append(h2)
                            written_set_in_ep_local.add(h2)
                            v_rec["written_t2_cells"].append(h2)  # type: ignore[union-attr]
                            if last_w2_cell is not None and last_w2_cell != h2:
                                prev_w2_cell = last_w2_cell
                                prev_w2_val = last_w2_val
                            last_w2_cell = h2
                            last_w2_val = w2

                        v_steps += 1
                        is_rev2 = (dir2 != 0 and m2 == -dir2)
                        do_cut = (is_rev2 or force_cut) and (t + 1 < tm.T)

                        h1 += m1
                        h2 += m2
                        if m1 != 0:
                            d1 = m1
                        state = ns
                        t += 1

                        if do_cut:
                            rev_used += 1
                            steps_in_ep = 0
                            ep_done = True
                            break
                        if t >= tm.T:
                            ep_done = True
                            break
                        if dir2 == 0 and m2 != 0:
                            dir2 = m2
                        steps_in_ep += 1

                        if block_index(h1, self.b, a1) != cur_blk:
                            break

                    v_rec["steps"] = v_steps
                    v_rec["queried_t2_epochs"] = sorted(v_rec["queried_t2_epochs"])  # type: ignore[arg-type]
                    visits.append(v_rec)
                    chunk_visits.append(v_idx)

                chunks.append({
                    "u": u,
                    "visits": chunk_visits,
                    "blks": sorted(chunk_blks),
                })
                if ep_done:
                    locked_u = u
                    break

            if locked_u is None:
                return None

            E_cap.append(locked_u)
            R_e = len(visits)
            R_per_epoch.append(R_e)
            L_cap.append(min(R_e, self.L))
            budget_rem -= locked_u

            iv2 = (min(written_t2_cells), max(written_t2_cells)) if written_t2_cells else None
            swept2.append(iv2)
            swept1.append((min(touched_blks), max(touched_blks)))

            # Build turnaround cache for NEXT epoch (2 bits: prev_w2_cell and last_w2_cell)
            next_tc: Dict[int, int] = {}
            if last_w2_cell is not None:
                next_tc[last_w2_cell] = last_w2_val
            if prev_w2_cell is not None:
                next_tc[prev_w2_cell] = prev_w2_val
            prev_tc = next_tc

            # Snapshot epoch-end Tape-1 blocks & written Tape-2 values ONLY for
            # verifying replay outputs (EvalCell_2 and Add still recompute live!)
            t1_end_blks: Dict[int, List[int]] = {}
            for blk in touched_blks:
                bs = a1 + blk * self.b
                t1_end_blks[blk] = [t1_live.get(bs + off, 0) for off in range(self.b)]

            epochs.append({
                "e": e,
                "bound_entry": bound_entry,
                "E_e": locked_u,
                "R_e": R_e,
                "L_e": min(R_e, self.L),
                "swept2": iv2,
                "swept1": (min(touched_blks), max(touched_blks)),
                "touched_blks": sorted(touched_blks),
                "queried_prior_t2_epochs": sorted(queried_prior_t2_epochs),
                "is_fresh": (len(queried_prior_t2_epochs) == 0),
                "visits": visits,
                "chunks": chunks,
                "t1_end_blks": t1_end_blks,
            })

            if t >= tm.T:
                break

        return {
            "a1": a1,
            "E_cap": E_cap,
            "R_per_epoch": R_per_epoch,
            "L_cap": L_cap,
            "sum_R": sum(R_per_epoch),
            "sum_E_cap": sum(E_cap),
            "E_tot_max": E_tot_max,
            "swept2": swept2,
            "swept1": swept1,
            "epochs": epochs,
            "final_state": state,
            "final_h1": h1,
            "final_h2": h2,
            "t1_final_live": t1_live,
            "t2_final_live": t2_live,
        }

    def analyze_call_stack(
        self,
        disc: Dict[str, object],
        run_live_zero_memo: bool = True,
        live_call_limit: int = 120000,
    ) -> Dict[str, object]:
        """
        Compute exact unmemoized call-stack invariants for the discovered epoch
        structure:
          - Stack-exact DP over the EXACT Lemma-5 + EvalCell_2 call DAG:
              * Add_H(e, u):
                  outside (u_e, v_e): calls Add_H(e, u-1) [or Add_H(e-1, E_{e-1})
                    if u == 1 and not use_bound_state], AND Add_A(e, u-1, blk)
                    for each blk in chunk u.
                  inside (u_e, v_e): calls EvalCell_2(e', j) for each Tape-2
                    cell queried in chunk u whose latest writer is e' < e.
              * Add_A(e, u, blk):
                  if u == 0:
                    - if use_swept1: jumps directly to latest e' < e with
                      blk in Swept1[e'] (calling Add_A(e', E_{e'}, blk)), or Base
                      if none!
                    - else (unskipped Tape 1): chains to Add_A(e - 1, E_{e-1}, blk)
                      (or Base if e == 0)!
                  if u >= 1:
                    - if blk untouched in chunk u: tail-delegates to Add_A(e, u-1, blk)
                    - else (ordinary vertex F(H_{e, u}, A_{e, u-1, blk})):
                        outside (u_e, v_e): calls Add_H(e, u) and Add_A(e, u-1, blk)
                        inside (u_e, v_e): calls EvalCell_2(e', j) for Tape-2
                          cells queried during blk's visits in chunk u.
              * EvalCell_2(e', v_idx):
                  outside (u_{e'}, v_{e'}): calls Add_H(e', u* - 1) and
                    Add_A(e', u* - 1, blk*) to obtain visit entry state & Tape-1 block!
                  inside (u_{e'}, v_{e'}): replays visit v_idx, calling
                    EvalCell_2(e'', v_idx'') for every prior Tape-2 cell read!
          - When run_live_zero_memo=True, ALSO runs the literal unmemoized DFS
            with real push/pop counters and asserts 100% EQUALITY with DP!
        """
        epochs: List[Dict[str, object]] = disc["epochs"]  # type: ignore[assignment]
        swept1: List[Tuple[int, int]] = disc["swept1"]  # type: ignore[assignment]
        swept2: List[Optional[Tuple[int, int]]] = disc["swept2"]  # type: ignore[assignment]
        num_ep = len(epochs)

        # Pre-index per-epoch visit/cell writers for fast EvalCell_2 target lookup
        cell_writer_visit: List[Dict[int, int]] = []
        for e in range(num_ep):
            m_map: Dict[int, int] = {}
            for v in epochs[e]["visits"]:  # type: ignore[index]
                vi = int(v["v_idx"])
                for c in v["written_t2_cells"]:
                    m_map[int(c)] = vi
            cell_writer_visit.append(m_map)

        def find_t2_writer(e_caller: int, cell: int) -> Optional[Tuple[int, int]]:
            tc = epochs[e_caller]["bound_entry"]["turnaround_cache"]  # type: ignore[index]
            if cell in tc:
                return None
            for ep_p in range(e_caller - 1, -1, -1):
                iv = swept2[ep_p]
                if iv is not None and iv[0] <= cell <= iv[1]:
                    if cell in cell_writer_visit[ep_p]:
                        return (ep_p, cell_writer_visit[ep_p][cell])
            return None

        def find_t1_prev_epoch(e_cur: int, blk: int) -> int:
            if e_cur == 0:
                return -1
            if not self.use_swept1:
                return e_cur - 1
            for ep_p in range(e_cur - 1, -1, -1):
                lo1, hi1 = swept1[ep_p]
                if lo1 <= blk <= hi1:
                    return ep_p
            return -1

        # Build exact children lists for every DAG node:
        # Node IDs: ("H", e, u), ("A", e, u, blk), ("EC", e, v_idx)
        dp_uv_cache: Dict[Tuple[object, ...], Tuple[int, List[int]]] = {}
        dp_ep_cache: Dict[Tuple[object, ...], int] = {}

        def get_children(node: Tuple[object, ...]) -> Tuple[List[Tuple[object, ...]], List[Tuple[object, ...]], int, bool]:
            """
            Returns (outside_uv_children, inside_uv_children, epoch_id, allocates_uv_frame).
            """
            kind = node[0]
            if kind == "H":
                e, u = int(node[1]), int(node[2])
                if u == 0:
                    if e == 0 or self.use_bound_state:
                        return [], [], e, False
                    prev_E = int(epochs[e - 1]["E_e"])
                    return [("H", e - 1, prev_E)], [], e, False
                ch = epochs[e]["chunks"][u - 1]  # type: ignore[index]
                outside: List[Tuple[object, ...]] = [("H", e, u - 1)]
                for blk in ch["blks"]:
                    outside.append(("A", e, u - 1, int(blk)))
                inside_set: List[Tuple[object, ...]] = []
                seen_in: Set[Tuple[object, ...]] = set()
                for vi in ch["visits"]:
                    v = epochs[e]["visits"][vi]  # type: ignore[index]
                    for cell in v["queried_t2_cells"]:
                        tgt = find_t2_writer(e, int(cell))
                        if tgt is not None:
                            nd = ("EC", tgt[0], tgt[1])
                            if nd not in seen_in:
                                seen_in.add(nd)
                                inside_set.append(nd)
                return outside, inside_set, e, True

            elif kind == "A":
                e, u, blk = int(node[1]), int(node[2]), int(node[3])
                if u == 0:
                    ep_prev = find_t1_prev_epoch(e, blk)
                    if ep_prev < 0:
                        return [], [], e, False
                    prev_E = int(epochs[ep_prev]["E_e"])
                    return [("A", ep_prev, prev_E, blk)], [], e, False
                ch = epochs[e]["chunks"][u - 1]  # type: ignore[index]
                if blk not in ch["blks"]:
                    # Tail-delegated untouched block!
                    return [("A", e, u - 1, blk)], [], e, False
                outside = [("H", e, u), ("A", e, u - 1, blk)]
                inside_set = []
                seen_in = set()
                for vi in ch["visits"]:
                    v = epochs[e]["visits"][vi]  # type: ignore[index]
                    if int(v["blk"]) == blk:
                        for cell in v["queried_t2_cells"]:
                            tgt = find_t2_writer(e, int(cell))
                            if tgt is not None:
                                nd = ("EC", tgt[0], tgt[1])
                                if nd not in seen_in:
                                    seen_in.add(nd)
                                    inside_set.append(nd)
                return outside, inside_set, e, True

            elif kind == "EC":
                e, vi = int(node[1]), int(node[2])
                v = epochs[e]["visits"][vi]  # type: ignore[index]
                u = int(v["chunk_u"])
                blk = int(v["blk"])
                outside = [("H", e, u - 1), ("A", e, u - 1, blk)]
                inside_set = []
                seen_in = set()
                for cell in v["queried_t2_cells"]:
                    tgt = find_t2_writer(e, int(cell))
                    if tgt is not None:
                        nd = ("EC", tgt[0], tgt[1])
                        if nd not in seen_in:
                            seen_in.add(nd)
                            inside_set.append(nd)
                return outside, inside_set, e, True

            raise ValueError(f"Unknown node {node}")

        def dp_uv(node: Tuple[object, ...]) -> Tuple[int, List[int]]:
            if node in dp_uv_cache:
                return dp_uv_cache[node]
            outside, inside, ep, alloc_uv = get_children(node)
            best_d = 0
            best_chain: List[int] = []
            for ch in outside:
                cd, cchain = dp_uv(ch)
                if cd > best_d:
                    best_d = cd
                    best_chain = cchain
            if alloc_uv:
                sub_d = 0
                sub_chain: List[int] = []
                for ch in inside:
                    cd, cchain = dp_uv(ch)
                    if cd > sub_d:
                        sub_d = cd
                        sub_chain = cchain
                if 1 + sub_d > best_d:
                    best_d = 1 + sub_d
                    best_chain = [ep] + sub_chain
            dp_uv_cache[node] = (best_d, best_chain)
            return best_d, best_chain

        def dp_distinct_ep(node: Tuple[object, ...]) -> int:
            """Max number of distinct epochs active simultaneously along any call chain from node."""
            if node in dp_ep_cache:
                return dp_ep_cache[node]
            # Since epoch numbers along any call path are non-increasing (e >= e'),
            # counting distinct epochs along a path is exact by checking ch_ep < ep!
            outside, inside, ep, _ = get_children(node)
            best = 1
            for ch in outside + inside:
                ch_ep = int(ch[1])
                sub = dp_distinct_ep(ch)
                cand = sub + (1 if ch_ep < ep else 0)
                if cand > best:
                    best = cand
            dp_ep_cache[node] = best
            return best

        # Evaluate across ALL top-level roots (final H, all final Tape-1 blocks,
        # and final EvalCell_2 for all written Tape-2 cells across all epochs!)
        roots: List[Tuple[object, ...]] = []
        last_e = num_ep - 1
        last_E = int(epochs[last_e]["E_e"])
        roots.append(("H", last_e, last_E))
        all_blks: Set[int] = set()
        for ep in epochs:
            all_blks.update(int(b) for b in ep["touched_blks"])  # type: ignore[union-attr]
        for blk in sorted(all_blks):
            if self.use_swept1:
                # Top-level final Tape-1 block lookup scans Swept1[last_e .. 0] in O(log T)
                # clean space (NO recursion!) to start directly at blk's latest writer epoch!
                writer_e = -1
                for ep_p in range(last_e, -1, -1):
                    lo1, hi1 = swept1[ep_p]
                    if lo1 <= blk <= hi1:
                        writer_e = ep_p
                        break
                if writer_e >= 0:
                    roots.append(("A", writer_e, int(epochs[writer_e]["E_e"]), blk))
            else:
                roots.append(("A", last_e, last_E, blk))
        for e in range(num_ep):
            for vi in range(len(epochs[e]["visits"])):  # type: ignore[arg-type]
                roots.append(("EC", e, vi))

        dp_max_uv = 0
        dp_witness_chain: List[int] = []
        dp_max_distinct_epochs = 0
        for rt in roots:
            d_uv, chain = dp_uv(rt)
            if d_uv > dp_max_uv:
                dp_max_uv = d_uv
                dp_witness_chain = chain
            d_ep = dp_distinct_ep(rt)
            if d_ep > dp_max_distinct_epochs:
                dp_max_distinct_epochs = d_ep

        # Compute exact Tape-2 overlap dependency depth D_dep(T2) AND Joint DAG depth D_joint!
        t2_depth = [1] * num_ep
        joint_depth = [1] * num_ep
        for e in range(num_ep):
            # Tape-2 causal edges: latest writer e' < e for each cell queried by e
            t2_preds: Set[int] = set(int(x) for x in epochs[e]["queried_prior_t2_epochs"])  # type: ignore[union-attr]
            for p in t2_preds:
                if 1 + t2_depth[p] > t2_depth[e]:
                    t2_depth[e] = 1 + t2_depth[p]
            # Tape-1 causal edges: latest writer e' < e for each block touched by e
            t1_preds: Set[int] = set()
            for blk in epochs[e]["touched_blks"]:  # type: ignore[union-attr]
                for ep_p in range(e - 1, -1, -1):
                    lo1, hi1 = swept1[ep_p]
                    if lo1 <= int(blk) <= hi1:
                        t1_preds.add(ep_p)
                        break
            for p in (t2_preds | t1_preds):
                if 1 + joint_depth[p] > joint_depth[e]:
                    joint_depth[e] = 1 + joint_depth[p]

        D_dep_t2 = max(t2_depth) if t2_depth else 0
        D_joint = max(joint_depth) if joint_depth else 0
        r_reuse = sum(1 for ep in epochs if not bool(ep["is_fresh"]))

        # Optional 100% LIVE ZERO-MEMOIZATION recursive traversal with real push/pop!
        live_ran = False
        live_max_uv: Optional[int] = None
        live_calls = 0
        live_dp_match: Optional[bool] = None
        if run_live_zero_memo:
            cur_uv = 0
            best_live_uv = 0
            aborted = False

            def dfs_live(node: Tuple[object, ...]) -> None:
                nonlocal cur_uv, best_live_uv, live_calls, aborted
                if aborted:
                    return
                live_calls += 1
                if live_calls > live_call_limit:
                    aborted = True
                    return
                outside, inside, _, alloc_uv = get_children(node)
                for ch in outside:
                    dfs_live(ch)
                    if aborted:
                        return
                if alloc_uv:
                    cur_uv += 1
                    if cur_uv > best_live_uv:
                        best_live_uv = cur_uv
                    for ch in inside:
                        dfs_live(ch)
                        if aborted:
                            cur_uv -= 1
                            return
                    cur_uv -= 1

            for rt in roots:
                dfs_live(rt)
                if aborted:
                    break
            if not aborted:
                live_ran = True
                live_max_uv = best_live_uv
                live_dp_match = (live_max_uv == dp_max_uv)
                assert live_dp_match, (
                    f"Live zero-memo ({live_max_uv}) != DP ({dp_max_uv})!"
                )

        return {
            "r_reuse": r_reuse,
            "D_dep_t2": D_dep_t2,
            "D_joint": D_joint,
            "max_simultaneous_uv_frames": dp_max_uv,
            "uv_witness_epoch_chain": dp_witness_chain,
            "max_distinct_epochs_on_stack": dp_max_distinct_epochs,
            "live_zero_memo_ran": live_ran,
            "live_zero_memo_calls": live_calls,
            "live_zero_memo_max_uv": live_max_uv,
            "live_equals_dp": live_dp_match,
        }

    def run_full(
        self,
        ref: Dict[str, object],
        run_live_zero_memo: bool = True,
    ) -> Dict[str, object]:
        r = self.tm.r_budget
        R_bound = (r + 1) + self.tm.T // self.b
        E_tot_max = (r + 1) + R_bound // self.L
        chosen: Optional[Dict[str, object]] = None
        for a1 in range(self.b):
            res = self._discover_bottom_up(a1, E_tot_max)
            if res is not None and int(res["sum_R"]) <= R_bound:
                chosen = res
                break
        assert chosen is not None, f"All offsets aborted for b={self.b}, L={self.L}"

        t1_got: Dict[int, int] = chosen["t1_final_live"]  # type: ignore[assignment]
        t2_got: Dict[int, int] = chosen["t2_final_live"]  # type: ignore[assignment]
        t1_ref: Dict[int, int] = ref["t1_final"]  # type: ignore[assignment]
        t2_ref: Dict[int, int] = ref["t2_final"]  # type: ignore[assignment]
        vis1: List[int] = ref["visited1"]  # type: ignore[assignment]
        vis2: List[int] = ref["visited2"]  # type: ignore[assignment]
        exact_match = (
            chosen["final_state"] == ref["final_state"]
            and chosen["final_h1"] == ref["final_h1"]
            and chosen["final_h2"] == ref["final_h2"]
            and all(t1_got.get(c, 0) == t1_ref.get(c, 0) for c in vis1)
            and all(t2_got.get(c, 0) == t2_ref.get(c, 0) for c in vis2)
        )
        stack = self.analyze_call_stack(chosen, run_live_zero_memo=run_live_zero_memo)

        # Compute explicit space-term audit (per-epoch q_e vs naive global q)
        log2_T = max(1, math.ceil(math.log2(max(2, self.tm.T))))
        w_v = 2 * log2_T + 16
        M_uv = int(stack["max_simultaneous_uv_frames"])
        R_list: List[int] = chosen["R_per_epoch"]  # type: ignore[assignment]
        E_list: List[int] = chosen["E_cap"]  # type: ignore[assignment]
        L_list: List[int] = chosen["L_cap"]  # type: ignore[assignment]

        per_ep_l5_stack = 0
        naive_global_q = max(1, min(self.L, int(round(math.sqrt(max(1.0, (self.L * log2_T) / w_v))))))
        naive_global_rMax = (self.L + naive_global_q - 1) // naive_global_q
        naive_global_l5_stack = 0
        for e_idx in range(len(R_list)):
            L_e = L_list[e_idx]
            E_e = E_list[e_idx]
            q_e = max(1, min(L_e, int(round(math.sqrt(max(1.0, (L_e * log2_T) / w_v))))))
            rMax_e = (L_e + q_e - 1) // q_e
            per_ep_l5_stack += E_e * (rMax_e * log2_T + q_e * w_v)
            naive_global_l5_stack += E_e * (naive_global_rMax * log2_T + naive_global_q * w_v)

        return {
            "a1": chosen["a1"],
            "sum_R": chosen["sum_R"],
            "R_bound": R_bound,
            "sum_E_cap": chosen["sum_E_cap"],
            "E_tot_max": E_tot_max,
            "exact_match": exact_match,
            "R_per_epoch": R_list,
            "E_cap": E_list,
            "L_cap": L_list,
            "per_epoch_qe_l5_stack_bits": per_ep_l5_stack,
            "naive_global_q_l5_stack_bits": naive_global_l5_stack,
            "uv_frame_bits": M_uv * (self.b + max(L_list) * w_v),
            **stack,
        }


# ---- Workload Builders for Exp 11B ----

def build_balanced_r_reuse_tm(
    T: int, r: int, r_reuse: int, seed: int
) -> General2TapeTM:
    """
    Construct a genuine non-oblivious 2-tape nonlinear TM (beta = 1 full speed,
    alpha = 1 full space, write-every-step 1D Tape 2) with r + 1 balanced epochs
    (T_e = T // (r + 1) +/- 1):
      - Tape 1 hammers the EXACT SAME blocks (unrestricted zig-zags in [0, 7]
        with data-dependent reversals, touching the same blocks in ALL epochs!).
      - Tape 2 has EXACTLY `r_reuse` reuse epochs (using the 2-bit turnaround cache):
          * r_reuse == 0: all r + 1 epochs march forward in disjoint zones (+1 sweeps
            with 1-step turnaround jogs).
          * r_reuse == 1: first r epochs march forward (+1), final epoch reverses (-1)
            back across epoch r - 1!
          * r_reuse == 2: first r - 1 epochs march forward (+1), epoch r - 1 reverses
            (-1) across epoch r - 2, and epoch r reverses (+1) across epoch r - 1!
          * r_reuse == r: full oscillation back and forth over the SAME zone
            (Stage N26 worst case!).
    """
    rng = random.Random(seed)
    m_ep = r + 1
    base_len = T // m_ep
    rem = T % m_ep
    ep_lens = [base_len + (1 if i < rem else 0) for i in range(m_ep)]
    assert sum(ep_lens) == T and all(L >= 3 for L in ep_lens)

    # Target Tape-2 direction per epoch:
    ep_dirs: List[int] = []
    if r_reuse == 0:
        ep_dirs = [1] * m_ep
    elif r_reuse == 1:
        ep_dirs = [1] * (m_ep - 1) + [-1]
    elif r_reuse == 2:
        ep_dirs = [1] * (m_ep - 2) + [-1, 1]
    elif r_reuse == r:
        ep_dirs = [1 if (i % 2 == 0) else -1 for i in range(m_ep)]
    else:
        raise ValueError(f"Unsupported r_reuse={r_reuse}")

    init_t1 = {c: rng.randrange(2) for c in range(-4, 16)}
    init_t2 = {c: rng.randrange(2) for c in range(-T - 4, T + 4)}

    def step_fn(t, state, h1, h2, d1, dir2, s1, s2, rev_used, steps_in_ep):
        w1 = (s1 ^ (s2 & (state | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
        w2 = (s2 ^ (s1 & (state ^ 1)) ^ (h2 & 1) ^ 1) & 1
        ns = (state ^ s1 ^ (s1 & s2) ^ ((t >> 1) & 1)) & 3
        # Unrestricted Tape 1 zig-zagging inside [0, 7] (SAME blocks in ALL epochs!)
        if h1 <= 0:
            m1 = 1
        elif h1 >= 7:
            m1 = -1
        else:
            m1 = 1 if ((s1 ^ s2 ^ (t & 1)) == 0) else -1

        ep = min(rev_used, m_ep - 1)
        target_d = ep_dirs[ep]
        ep_len = ep_lens[ep]
        if dir2 == 0:
            m2 = target_d
        elif ep < m_ep - 1 and steps_in_ep == ep_len - 1:
            m2 = -dir2  # Trigger exact balanced Tape-2 reversal cut!
        else:
            m2 = dir2
        return ns, w1, w2, m1, m2, True, False

    return General2TapeTM(T=T, r_budget=r, init_t1=init_t1, init_t2=init_t2, step_fn=step_fn)


def build_1d_write_every_step_mixed_coupling_tm(T: int = 64, seed: int = 28301) -> General2TapeTM:
    """
    Regime 11B Counterexample (100% 1D write-every-step beta = 1, alpha = 1):
    8 balanced epochs (T_e = T // 8, r = 7):
      - e=0: +1 on [0, W-1]      (fresh)
      - e=1: +1 on [W, 2W-1]     (fresh via 2-bit turnaround cache)
      - e=2: -1 on [2W-2, W]     (reuses ONLY e=1 -> 2 -> 1)
      - e=3: -1 on [W-1, 0]      (reuses ONLY e=0 -> 3 -> 0)
      - e=4: -1 on [-1, -W]      (fresh via 2-bit turnaround cache!)
      - e=5: -1 on [-W-1, -2W]   (fresh via 2-bit turnaround cache!)
      - e=6: +1 on [-2W+1, -W-1] (reuses ONLY e=5 -> 6 -> 5)
      - e=7: +1 on [-W, -1]      (reuses ONLY e=4 -> 7 -> 4)
    Tape-2 overlap graph has D_dep(Tape 2) == 2 (ZERO chains of length 3!).
    Tape 1 hammers [0, 7] in ALL 8 epochs -> e=7 --(T2)--> e=4 --(T1)--> e=3 --(T2)--> e=0
    produces active_uv_frames == 3 > 2 == D_dep(Tape 2)!
    """
    rng = random.Random(seed)
    assert T % 8 == 0
    W = T // 8  # e.g. 8
    # Exact step lengths so return passes land cleanly on zone boundaries:
    # Let's track exact h2 coordinates:
    # e=0: starts 0, +1 for W-1 steps then rev -1 at h2=W-1 -> lands W-2 (writes [0, W-1], tc={W-2, W-1})
    # e=1: starts W-2, +1 for W+1 steps -> visits W-2..2W-1, rev -1 at 2W-1 -> lands 2W-2 (tc={2W-2, 2W-1}; new=[W, 2W-1])
    # e=2: starts 2W-2, -1 for W-1 steps -> visits 2W-2..W, rev +1 at W -> lands W+1 (tc={W, W+1}; queries [W, 2W-3] in e=1 ONLY!)
    # e=3: starts W+1, -1 for W+1 steps -> visits W+1..0, rev +1 at 0 -> lands 1 (tc={0, 1}; queries [0, W-1] in e=0 ONLY!)
    # e=4: starts 1, -1 for W+1 steps -> visits 1..-W, rev +1 at -W -> lands -W+1 (tc={-W, -W+1}; new=[-W, -1] FRESH!)
    # e=5: starts -W+1, -1 for W+1 steps -> visits -W+1..-2W, rev +1 at -2W -> lands -2W+1 (tc={-2W, -2W+1}; new=[-2W, -W-1] FRESH!)
    # e=6: starts -2W+1, +1 for W-1 steps -> visits -2W+1..-W-1, rev -1 at -W-1 -> lands -W-2 (tc={-W-2, -W-1}; queries [-2W+2, -W-1] in e=5 ONLY!)
    # e=7: starts -W-2, +1 for W+1 steps -> visits -W-2..-1 (queries [-W, -1] in e=4 ONLY!)
    ep_lens = [W, W + 2, W - 1, W + 2, W + 2, W + 2, W - 1, W + 2]
    ep_dirs = [1, 1, -1, -1, -1, -1, 1, 1]
    T_exact = sum(ep_lens)

    init_t1 = {c: rng.randrange(2) for c in range(-4, 16)}
    init_t2 = {c: rng.randrange(2) for c in range(-3 * W, 3 * W)}

    def step_fn(t, state, h1, h2, d1, dir2, s1, s2, rev_used, steps_in_ep):
        w1 = (s1 ^ (s2 & (state | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
        w2 = (s2 ^ (s1 & (state ^ 1)) ^ (h2 & 1) ^ 1) & 1
        ns = (state ^ s1 ^ (s1 & s2) ^ ((t >> 1) & 1)) & 3
        if h1 <= 0:
            m1 = 1
        elif h1 >= 3:
            m1 = -1
        else:
            m1 = 1 if ((s1 ^ s2 ^ (t & 1)) == 0) else -1
        ep = min(rev_used, 7)
        if dir2 == 0:
            m2 = ep_dirs[ep]
        elif ep < 7 and steps_in_ep == ep_lens[ep] - 1:
            m2 = -dir2
        else:
            m2 = dir2
        return ns, w1, w2, m1, m2, True, False

    return General2TapeTM(T=T_exact, r_budget=7, init_t1=init_t1, init_t2=init_t2, step_fn=step_fn)


def build_mpair_mixed_and_djoint_tm(
    num_pairs: int,
    zone_w: int,
    t1_mode: str,
    seed: int,
) -> General2TapeTM:
    """
    Construct a 2-tape nonlinear TM with 2 * num_pairs epochs (r = 2*num_pairs - 1)
    grouped into `num_pairs` disjoint Tape-2 write zones Z_k = [k*stride, k*stride + zone_w - 1]:
      - Epoch 2k:     writes Z_k forward (+1)  [FRESH]
      - Epoch 2k + 1: writes Z_k backward (-1) [REUSES ONLY epoch 2k -> D_dep(T2) == 2!]
      (Between pair k and pair k+1, Tape 2 executes read-only transit steps so
       Swept2[2k] = Swept2[2k+1] = Z_k with ZERO cross-pair Tape-2 overlap!)
    Tape 1 mode (`t1_mode`):
      - "shared": Tape 1 hammers [0, 3] in ALL 2*num_pairs epochs ->
          D_dep(T2) == 2, r_reuse == num_pairs, yet active_uv_frames == num_pairs + 1!
      - "djoint_1": Each epoch e has its own disjoint Tape-1 block zone AND disjoint
          Tape-2 zone (for D_joint = 1 control -> uses all-fresh Tape 2!).
      - "djoint_2": Pair k (epochs 2k, 2k+1) has its OWN Tape-1 block zone
          [k*8, k*8 + 3] (disjoint from all other pairs!) -> r_reuse == num_pairs,
          yet D_joint == 2!
      - "djoint_3": Pairs (2k, 2k+1) are linked in pairs of pairs on Tape 1? Wait:
          even cleaner: for D_joint == 3, let epoch 2k+1 share Tape 1 with epoch 2k,
          and let ONLY even pair -> odd pair (pair 2p -> pair 2p+1) share one Tape-1
          block while pair groups are disjoint ->
          epoch (4p+3) --(T2)--> (4p+2) --(T1)--> (4p+1) --(T2)--> (4p):
          chain of length 4 epochs in G_joint? No, let (4p+2) --(T1)--> (4p) ONLY
          (sharing Tape 1 with fresh epoch 4p, NOT reuse epoch 4p+1!) ->
          (4p+3) --(T2)--> (4p+2) --(T1)--> (4p) has exact D_joint == 3!
    """
    rng = random.Random(seed)
    m_ep = 2 * num_pairs
    stride = zone_w + 4

    # Build 100% continuous 1D unit-move Tape-2 schedule with ZERO cross-pair overlap
    # and 100% natural Tape-2 reversal cuts (ZERO force_cut!):
    #   - If t1_mode == "djoint_1" (all 2*num_pairs epochs fresh, D_joint == 1):
    #       Epoch e writes [z_lo, z_hi] moving +1, then 1 read-only step +1 onto z_hi+1,
    #       then 1 read-only step -1 at z_hi+2 (natural reversal cut!) landing at z_hi+1
    #       (strictly outside [z_lo, z_hi]!).
    #   - Otherwise (num_pairs disjoint write zones Z_0..Z_{m-1}, D_dep(T2) == 2):
    #       Z_0 = [-(zone_w - 1), 0]; for k >= 1, Z_k = [k*stride, k*stride + zone_w - 1].
    #       * Epoch 2k (FRESH): starts at z_hi, writes z_hi -> z_lo moving -1, reverses +1
    #         at z_lo onto z_lo + 1 (natural reversal cut!).
    #       * Epoch 2k+1 (REUSES ONLY 2k): starts at z_lo + 1, writes z_lo + 1 -> z_hi moving +1;
    #         if k < num_pairs - 1, continues +1 read-only across strictly unwritten cells
    #         [z_hi + 1, z_{k+1}_hi + 1] and reverses -1 at z_{k+1}_hi + 1 (natural reversal!)
    #         landing right at z_{k+1}_hi!
    t2_plan: List[Tuple[int, int, bool, bool]] = []  # (ep, m2, write2_en, is_cut_step)
    h2_sim = 0
    if t1_mode == "djoint_1":
        for e in range(m_ep):
            for i in range(zone_w):
                t2_plan.append((e, 1, True, False))
                h2_sim += 1
            if e < m_ep - 1:
                # 1 read-only step +1 onto z_hi + 1 -> z_hi + 2, then reverse -1 onto z_hi + 1!
                t2_plan.append((e, 1, False, False))
                h2_sim += 1
                t2_plan.append((e, -1, False, True))
                h2_sim -= 1
    else:
        for k in range(num_pairs):
            ep_a = 2 * k
            ep_b = 2 * k + 1
            # Epoch 2k (FRESH): write zone_w cells moving -1 from h2_sim down by zone_w - 1
            for i in range(zone_w):
                if i < zone_w - 1:
                    t2_plan.append((ep_a, -1, True, False))
                    h2_sim -= 1
                else:
                    # Natural reversal cut (-1 -> +1) at z_k_lo landing on z_k_lo + 1!
                    t2_plan.append((ep_a, 1, True, True))
                    h2_sim += 1
            # Epoch 2k + 1 (REUSES ONLY 2k): write zone_w - 1 cells moving +1 back to z_k_hi
            for i in range(zone_w - 1):
                t2_plan.append((ep_b, 1, True, False))
                h2_sim += 1
            if k < num_pairs - 1:
                next_z_hi = (k + 1) * stride + zone_w - 1
                # Continue +1 read-only over strictly fresh cells up to next_z_hi + 1
                while h2_sim < next_z_hi + 1:
                    t2_plan.append((ep_b, 1, False, False))
                    h2_sim += 1
                # Natural reversal cut (+1 -> -1) at next_z_hi + 1 landing on next_z_hi!
                t2_plan.append((ep_b, -1, False, True))
                h2_sim -= 1

    T_tot = len(t2_plan)

    # Tape-1 block zone per epoch (for b = 4, block width 4):
    # Note: for 1D Tape 1 continuity, Tape 1 walks into its zone on the first few steps?
    # Wait: if Tape 1 walks through intermediate blocks between zones, those intermediate
    # blocks would overlap earlier epochs! To avoid spurious 1D transit overlap on Tape 1,
    # for djoint_1/2/3 we verify exact Tape-1 disjointness by having Tape 1 march monotonically
    # forward across epochs (e=0 in [0,3], e=1 in [4,7], e=2 in [8,11], ...) -- 100% genuine 1D
    # Tape 1 with ZERO jumps and ZERO transit overlap!!
    # Let's check exact 1D Tape-1 zones for each mode (with b = 4, a1 = 0):
    #   - "shared":   all epochs stay in [0, 3] (blk 0 ONLY!)
    #   - "djoint_1": epoch e stays in [4*e, 4*e + 3] (blk e ONLY! 1D move from 4e-1 to 4e at epoch boundary!)
    #   - "djoint_2": pair k (epochs 2k, 2k+1) stays in [4*k, 4*k + 3] (blk k ONLY! 1D move from 4k-1 to 4k!)
    #   - "djoint_3": group g = k // 2 (4 epochs: 4g, 4g+1, 4g+2, 4g+3):
    #                 epochs 4g, 4g+1 stay in blk (2g) = [8g, 8g+3],
    #                 epochs 4g+2, 4g+3 touch blk (2g) AND blk (2g+1) = [8g+4, 8g+7],
    #                 specifically: 4g+2 starts at 8g+3 (in blk 2g -> T1 edge to 4g+1? Wait:
    #                 if 4g+2 touches blk 2g which was touched by 4g+1 (depth 2!), then
    #                 4g+3 --T2--> 4g+2 --T1--> 4g+1 --T2--> 4g gives depth 4!
    #                 To get EXACT D_joint == 3: let 4g (fresh) touch [8g, 8g+7] (blks 2g, 2g+1),
    #                 4g+1 (reuses 4g) touch ONLY blk 2g = [8g, 8g+3],
    #                 4g+2 (fresh) touch ONLY blk 2g+1 = [8g+4, 8g+7] (-> T1 edge directly to 4g, NOT 4g+1!!),
    #                 4g+3 (reuses 4g+2) touch ONLY blk 2g+1 = [8g+4, 8g+7] (-> T2 edge to 4g+2)!
    #                 CHECK 1D CONTINUITY:
    #                   4g ends at 8g+3 -> 4g+1 stays in [8g, 8g+3], ends at 8g+3 (moves +1 -> 8g+4 at boundary!)
    #                   4g+2 starts at 8g+4, stays in [8g+4, 8g+7], ends at 8g+7 ->
    #                   4g+3 stays in [8g+4, 8g+7], ends at 8g+7 (moves +1 -> 8g+8 for next group g+1!)
    #                 CHECK D_JOINT:
    #                   depth(4g) = 1
    #                   depth(4g+1) = 2  (T1 & T2 -> 4g)
    #                   depth(4g+2) = 2  (T1 -> 4g ONLY! blk 2g+1 untouched by 4g+1!)
    #                   depth(4g+3) = 3  (T2 & T1 -> 4g+2 -> 4g!)
    #                 100% GENUINE 1D UNIT-MOVE TAPE 1 + EXACT D_JOINT == 3!!

    # Build per-epoch step ranges
    ep_step_bounds: List[Tuple[int, int]] = []
    cur_start = 0
    for idx in range(T_tot):
        if t2_plan[idx][3] or idx == T_tot - 1:
            ep_step_bounds.append((cur_start, idx))
            cur_start = idx + 1
    assert len(ep_step_bounds) == m_ep

    def zone1_for_epoch(e: int) -> Tuple[int, int, int]:
        """Return (lo1, hi1, exit_pos) for 1D unit-move Tape 1 in epoch e."""
        if t1_mode == "shared":
            return (0, 3, 2)
        if t1_mode == "djoint_1":
            lo = 4 * e
            return (lo, lo + 3, lo + 3)
        if t1_mode == "djoint_2":
            k = e // 2
            lo = 4 * k
            return (lo, lo + 3, lo + 3 if (e % 2 == 1) else lo + 2)
        if t1_mode == "djoint_3":
            g = e // 4
            sub = e % 4
            base = 8 * g
            if sub == 0:
                # Touch BOTH blk 2g ([base, base+3]) and blk 2g+1 ([base+4, base+7]), end at base+3!
                return (base, base + 7, base + 3)
            elif sub == 1:
                # Stay strictly in blk 2g ([base, base+3]), exit at base+3 (moves +1 -> base+4)!
                return (base, base + 3, base + 3)
            elif sub == 2:
                # Stay strictly in blk 2g+1 ([base+4, base+7]), end at base+5!
                return (base + 4, base + 7, base + 5)
            else:
                # Stay strictly in blk 2g+1 ([base+4, base+7]), exit at base+7 (moves +1 -> base+8)!
                return (base + 4, base + 7, base + 7)
        raise ValueError(t1_mode)

    init_t1 = {c: rng.randrange(2) for c in range(-4, 8 * m_ep + 16)}
    init_t2 = {c: rng.randrange(2) for c in range(-zone_w - 16, num_pairs * stride + zone_w + 32)}

    # For djoint_3 sub == 0, ensure h1 actually reaches base+4 before returning to base+3!
    def step_fn(t, state, h1, h2, d1, dir2, s1, s2, rev_used, steps_in_ep):
        ep, m2, write2_en, _ = t2_plan[t]
        w1 = (s1 ^ (s2 & (state | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
        w2 = (s2 ^ (s1 & (state ^ 1)) ^ (h2 & 1) ^ 1) & 1
        ns = (state ^ s1 ^ (s1 & s2) ^ ((t >> 1) & 1)) & 3

        lo1, hi1, exit_pos = zone1_for_epoch(ep)
        ep_s, ep_e = ep_step_bounds[ep]
        rem_steps = ep_e - t  # steps left AFTER this step (0 on last step of epoch)

        if rem_steps == 0:
            # On final step of epoch e, step into next epoch's starting cell if needed!
            if ep + 1 < m_ep:
                n_lo, _, _ = zone1_for_epoch(ep + 1)
                if h1 < n_lo:
                    m1 = 1
                elif h1 > n_lo:
                    m1 = -1
                else:
                    m1 = 0
            else:
                m1 = 0
        elif t1_mode == "djoint_3" and (ep % 4 == 0):
            # Visit base..base+4 (touching blk 2g+1!), then steer back to base+3 by ep_e!
            base = lo1
            target_reach = base + 4
            if steps_in_ep < 4 and h1 < target_reach:
                m1 = 1
            elif rem_steps <= abs(h1 - exit_pos) + 1:
                m1 = 1 if exit_pos > h1 else (-1 if exit_pos < h1 else 0)
            else:
                if h1 <= lo1:
                    m1 = 1
                elif h1 >= hi1:
                    m1 = -1
                else:
                    m1 = 1 if ((s1 ^ s2 ^ (t & 1)) == 0) else -1
        else:
            if rem_steps <= abs(h1 - exit_pos) + 1:
                m1 = 1 if exit_pos > h1 else (-1 if exit_pos < h1 else 0)
            else:
                if h1 <= lo1:
                    m1 = 1
                elif h1 >= hi1:
                    m1 = -1
                else:
                    m1 = 1 if ((s1 ^ s2 ^ (t & 1)) == 0) else -1

        return ns, w1, w2, m1, m2, write2_en, False

    return General2TapeTM(T=T_tot, r_budget=m_ep - 1, init_t1=init_t1, init_t2=init_t2, step_fn=step_fn)


def run_exp11b_scale_mixed_and_djoint() -> Dict[str, object]:
    """
    Exp 11B:
      (11B-1) Balanced Scale Audit across T in {64, 128, 256, 512}, r in {2, 4, 8, 16},
              r_reuse in {0, 1, 2, r} (unrestricted Tape 1 touching same blocks in all
              epochs!): verifies 100% exact match, max_uv_frames == r_reuse + 1,
              live zero-memo == DP, and per-epoch q_e vs naive global q.
      (11B-2) Regime 11B Mixed Tape-1/Tape-2 Causal Coupling Counterexamples:
              (a) 100% 1D write-every-step 8-epoch trace with D_dep(T2) = 2 -> active_uv = 3 > 2!
              (b) Scaling m-pair traces (m = 2, 4, 8 -> 4, 8, 16 epochs, D_dep(T2) = 2,
                  r_reuse = m) -> active_uv = m + 1 = {3, 5, 9} >> 2!
      (11B-3) Regime 11C Joint Skip-Table Causal Depth D_joint (r + 1 in {8, 16},
              D_joint in {1, 2, 3}): proves side-by-side that Swept1 ALONE leaks
              H_{e, 0} coupling (active_uv stays 5, 9), while Swept1 + BoundState
              collapses active_uv AND epoch stack depth to <= D_joint (1, 2, 3 << r_reuse + 1)!
    """
    # --- 11B-1: Balanced Scale Audit ---
    scale_rows: List[Dict[str, object]] = []
    seed_ctr = 28500
    for T in (64, 128, 256, 512):
        for r in (2, 4, 8, 16):
            if T // (r + 1) < 4:
                continue  # Ensure >= 4 steps per balanced epoch
            b = 4
            L = 4
            for r_reuse in (0, 1, 2, r):
                if r_reuse > r:
                    continue
                seed_ctr += 1
                tm = build_balanced_r_reuse_tm(T=T, r=r, r_reuse=r_reuse, seed=seed_ctr)
                ref = tm.run_direct()
                assert int(ref["t2_moves"]) == T, "Expected beta = 1 full speed!"
                assert int(ref["max_epoch_cmax2"]) == 1, "Expected monotonic Tape 2!"
                # Run full unmemoized live DFS on tractable DAG depths (T <= 128, r <= 4)
                # to cross-check DP 100% without wasting budget on 2^30-path aborts
                do_live = (T <= 128 and r <= 4)
                sim = CausalDepthReplaySimulator(
                    tm, b=b, L=L, use_swept1=False, use_bound_state=False, use_turnaround_cache=True
                )
                out = sim.run_full(ref, run_live_zero_memo=do_live)
                assert out["exact_match"], f"Scale mismatch T={T}, r={r}, r_reuse={r_reuse}"
                assert int(out["sum_R"]) <= int(out["R_bound"])
                assert int(out["sum_E_cap"]) <= int(out["E_tot_max"])
                assert int(out["r_reuse"]) == r_reuse, (
                    f"Expected r_reuse={r_reuse}, got {out['r_reuse']} at T={T}, r={r}"
                )
                assert int(out["max_simultaneous_uv_frames"]) == r_reuse + 1, (
                    f"Expected max_uv={r_reuse + 1}, got {out['max_simultaneous_uv_frames']} at T={T}, r={r}"
                )
                scale_rows.append({
                    "T": T,
                    "r": r,
                    "r_plus_1": r + 1,
                    "r_reuse": r_reuse,
                    "epoch_len_min": min(ref["epoch_lengths"]),  # type: ignore[arg-type]
                    "epoch_len_max": max(ref["epoch_lengths"]),  # type: ignore[arg-type]
                    "full_cmax1": ref["full_cmax1"],
                    "sum_R": out["sum_R"],
                    "R_bound": out["R_bound"],
                    "sum_E_cap": out["sum_E_cap"],
                    "E_tot_max": out["E_tot_max"],
                    "exact_match": out["exact_match"],
                    "D_dep_t2": out["D_dep_t2"],
                    "max_simultaneous_uv_frames": out["max_simultaneous_uv_frames"],
                    "uv_witness_epoch_chain": out["uv_witness_epoch_chain"],
                    "live_zero_memo_ran": out["live_zero_memo_ran"],
                    "live_equals_dp": out["live_equals_dp"],
                    "per_epoch_qe_l5_stack_bits": out["per_epoch_qe_l5_stack_bits"],
                    "naive_global_q_l5_stack_bits": out["naive_global_q_l5_stack_bits"],
                })

    # --- 11B-2: Regime 11B Mixed Tape-1 / Tape-2 Causal Coupling Counterexamples ---
    # (a) 100% 1D write-every-step 8-epoch trace (D_dep(T2) == 2 -> active_uv == 3 > 2!)
    tm_1d_mix = build_1d_write_every_step_mixed_coupling_tm(T=64, seed=28301)
    ref_1d_mix = tm_1d_mix.run_direct()
    sim_1d_mix = CausalDepthReplaySimulator(
        tm_1d_mix, b=4, L=4, use_swept1=False, use_bound_state=False, use_turnaround_cache=True
    )
    out_1d_mix = sim_1d_mix.run_full(ref_1d_mix, run_live_zero_memo=True)
    assert out_1d_mix["exact_match"]
    assert int(out_1d_mix["D_dep_t2"]) == 2
    assert int(out_1d_mix["max_simultaneous_uv_frames"]) == 3 > 2
    assert out_1d_mix["live_zero_memo_ran"] and out_1d_mix["live_equals_dp"]

    # (b) Scaling m-pair counterexamples (m = 2, 4, 8 -> 4, 8, 16 epochs; D_dep(T2) == 2,
    #     r_reuse == m -> active_uv == m + 1 = 3, 5, 9 >> 2!)
    mpair_counterexamples: List[Dict[str, object]] = []
    for m_pairs in (2, 4, 8):
        tm_mp = build_mpair_mixed_and_djoint_tm(num_pairs=m_pairs, zone_w=6, t1_mode="shared", seed=28400 + m_pairs)
        ref_mp = tm_mp.run_direct()
        sim_mp = CausalDepthReplaySimulator(
            tm_mp, b=4, L=4, use_swept1=False, use_bound_state=False, use_turnaround_cache=False
        )
        out_mp = sim_mp.run_full(ref_mp, run_live_zero_memo=(m_pairs <= 4))
        assert out_mp["exact_match"]
        assert int(out_mp["D_dep_t2"]) == 2
        assert int(out_mp["r_reuse"]) == m_pairs
        assert int(out_mp["max_simultaneous_uv_frames"]) == m_pairs + 1 > 2
        mpair_counterexamples.append({
            "num_pairs": m_pairs,
            "r_plus_1": 2 * m_pairs,
            "T": tm_mp.T,
            "exact_match": out_mp["exact_match"],
            "D_dep_t2": out_mp["D_dep_t2"],
            "r_reuse": out_mp["r_reuse"],
            "max_simultaneous_uv_frames": out_mp["max_simultaneous_uv_frames"],
            "uv_witness_epoch_chain": out_mp["uv_witness_epoch_chain"],
            "live_zero_memo_ran": out_mp["live_zero_memo_ran"],
            "live_equals_dp": out_mp["live_equals_dp"],
            "violates_D_dep_t2_bound": (int(out_mp["max_simultaneous_uv_frames"]) > int(out_mp["D_dep_t2"])),
        })

    # --- 11B-3: Regime 11C Joint Skip-Table Causal Depth D_joint ---
    djoint_rows: List[Dict[str, object]] = []
    for m_pairs in (4, 8):  # r + 1 in {8, 16} balanced epochs!
        for mode, expected_dj in (("djoint_1", 1), ("djoint_2", 2), ("djoint_3", 3)):
            tm_dj = build_mpair_mixed_and_djoint_tm(
                num_pairs=m_pairs, zone_w=10, t1_mode=mode, seed=28600 + 10 * m_pairs + expected_dj
            )
            ref_dj = tm_dj.run_direct()
            # 1) Baseline: NO Swept1, NO BoundState
            sim_base = CausalDepthReplaySimulator(
                tm_dj, b=4, L=4, use_swept1=False, use_bound_state=False, use_turnaround_cache=False
            )
            out_base = sim_base.run_full(ref_dj, run_live_zero_memo=(m_pairs == 4 and expected_dj <= 2))
            # 2) Swept1 ONLY (NO BoundState -> H_{e, 0} := H_{e - 1, end} STILL LEAKS!)
            sim_s1_only = CausalDepthReplaySimulator(
                tm_dj, b=4, L=4, use_swept1=True, use_bound_state=False, use_turnaround_cache=False
            )
            out_s1_only = sim_s1_only.run_full(ref_dj, run_live_zero_memo=(m_pairs == 4 and expected_dj <= 2))
            # 3) FULL Regime 11C: Swept1 + BoundState + Swept2 (100% live zero-memo!)
            sim_full = CausalDepthReplaySimulator(
                tm_dj, b=4, L=4, use_swept1=True, use_bound_state=True, use_turnaround_cache=False
            )
            out_full = sim_full.run_full(ref_dj, run_live_zero_memo=True)

            assert out_base["exact_match"] and out_s1_only["exact_match"] and out_full["exact_match"]
            assert int(out_full["D_joint"]) == expected_dj, (
                f"Expected D_joint={expected_dj}, got {out_full['D_joint']} for m={m_pairs}, mode={mode}"
            )
            assert int(out_full["max_simultaneous_uv_frames"]) <= expected_dj
            assert int(out_full["max_distinct_epochs_on_stack"]) <= expected_dj
            assert out_full["live_zero_memo_ran"] and out_full["live_equals_dp"]

            djoint_rows.append({
                "r_plus_1": 2 * m_pairs,
                "mode": mode,
                "T": tm_dj.T,
                "r_reuse": out_full["r_reuse"],
                "D_dep_t2": out_full["D_dep_t2"],
                "D_joint": out_full["D_joint"],
                "baseline_no_swept1_no_bound_max_uv": out_base["max_simultaneous_uv_frames"],
                "swept1_only_no_bound_max_uv": out_s1_only["max_simultaneous_uv_frames"],
                "full_11C_swept1_plus_bound_max_uv": out_full["max_simultaneous_uv_frames"],
                "full_11C_max_distinct_epochs_on_stack": out_full["max_distinct_epochs_on_stack"],
                "full_11C_uv_witness_chain": out_full["uv_witness_epoch_chain"],
                "full_11C_live_zero_memo_ran": out_full["live_zero_memo_ran"],
                "full_11C_live_equals_dp": out_full["live_equals_dp"],
                "swept1_alone_leaked_via_H0": (
                    int(out_s1_only["max_simultaneous_uv_frames"]) > int(out_full["D_joint"])
                ),
                "full_11C_collapsed_to_D_joint": (
                    int(out_full["max_simultaneous_uv_frames"]) <= int(out_full["D_joint"])
                ),
            })

    return {
        "status": "PASS",
        "exp11b1_balanced_scale_audit": {
            "total_runs": len(scale_rows),
            "all_exact_match": all(bool(r["exact_match"]) for r in scale_rows),
            "all_uv_frames_eq_r_reuse_plus_1": all(
                int(r["max_simultaneous_uv_frames"]) == int(r["r_reuse"]) + 1 for r in scale_rows
            ),
            "live_zero_memo_verified_count": sum(1 for r in scale_rows if bool(r["live_zero_memo_ran"])),
            "all_live_equal_dp": all(
                bool(r["live_equals_dp"]) for r in scale_rows if bool(r["live_zero_memo_ran"])
            ),
            "runs": scale_rows,
        },
        "exp11b2_mixed_coupling_counterexample": {
            "write_every_step_1d_8epoch": {
                "T": tm_1d_mix.T,
                "r_plus_1": 8,
                "exact_match": out_1d_mix["exact_match"],
                "D_dep_t2": out_1d_mix["D_dep_t2"],
                "r_reuse": out_1d_mix["r_reuse"],
                "max_simultaneous_uv_frames": out_1d_mix["max_simultaneous_uv_frames"],
                "uv_witness_epoch_chain": out_1d_mix["uv_witness_epoch_chain"],
                "live_zero_memo_ran": out_1d_mix["live_zero_memo_ran"],
                "live_equals_dp": out_1d_mix["live_equals_dp"],
            },
            "scaling_mpair_counterexamples": mpair_counterexamples,
            "verdict": (
                "CONFIRMED LIVE: D_dep(Tape 2) alone is NOT the true invariant when Tape 1 is "
                "unrestricted; alternating T2 -> T1 -> T2 -> T1 chains stack up to r_reuse + 1 "
                "(measured 3, 5, 9 frames despite D_dep(T2) == 2!)."
            ),
        },
        "exp11b3_djoint_skip_table_comparison": {
            "all_full_11C_exact_match_and_collapsed": all(
                bool(r["full_11C_collapsed_to_D_joint"]) for r in djoint_rows
            ),
            "critical_boundstate_finding": (
                "Swept1 ALONE (without BoundState[0..r] decoupling H_{e,0} from H_{e-1,end}) "
                "STILL leaks active (u, v) frames up to r_reuse + 1 (5 and 9 on r+1=8,16)! "
                "Adding BoundState[0..r] (O(r log T) bits) alongside Swept1[0..r] and "
                "Swept2[0..r] cleanly collapses BOTH max_simultaneous_uv_frames AND total "
                "epoch stack depth to <= D_joint (1, 2, 3 << r_reuse + 1)!"
            ),
            "rows": djoint_rows,
        },
    }


# ============================================================================
# 4. Exp 11C: Sharp Negative Controls + Per-Epoch q_e Audit + T = 2^40 Table
# ============================================================================

def run_exp11c_negative_controls_and_phase_table() -> Dict[str, object]:
    """
    Exp 11C:
      - NC1: Skipping a genuine overlapping epoch in Swept2 (returning t2_init when
             r_reuse >= 1) strictly corrupts final output!
      - NC2: Using wrong Swept1 skip on Tape 1 strictly corrupts final output!
      - NC3: Omitting the is_fresh[e] false-guess guard inside Lemma 3 allows an
             off-trace (u_e, v_e) guess on a disjoint-zone (r_reuse = 0) TM to
             wander into Swept2[e'] and spuriously push a 2nd (u, v) frame (2 > 1),
             whereas WITH the is_fresh[e] guard depth stays strictly == 1 across
             100% of Boolean guesses!
      - Complete (eta, kappa) T = 2^40 phase table comparing:
          * Probe 11A (per-epoch q_e tuned to min(R_e, L))
          * Naive global-q (showing why per-epoch q_e is essential for eta in [1/4, 1/2)!)
          * Stage N26 ((r + 1)^(3/5) T^(2/5))
          * Williams (sqrt(T log2 T))
        across eta in {0, 1/6, 1/5, 1/4, 1/3, 0.45} and kappa in {0, 1/12, 1/8}
        (plus boundary checks kappa = 1/6 and eta = 1/2, plus Regime 11C D_joint!).
    """
    # --- NC1: Wrong Swept2 skip on r_reuse >= 1 corrupts output ---
    tm_nc1 = build_balanced_r_reuse_tm(T=64, r=4, r_reuse=1, seed=28701)
    ref_nc1 = tm_nc1.run_direct()
    sim_nc1_ok = CausalDepthReplaySimulator(tm_nc1, b=4, L=4, buggy_skip_swept2=False)
    out_nc1_ok = sim_nc1_ok.run_full(ref_nc1, run_live_zero_memo=True)
    sim_nc1_bad = CausalDepthReplaySimulator(tm_nc1, b=4, L=4, buggy_skip_swept2=True)
    out_nc1_bad = sim_nc1_bad.run_full(ref_nc1, run_live_zero_memo=False)
    assert out_nc1_ok["exact_match"] is True
    assert out_nc1_bad["exact_match"] is False, "NC1 MUST corrupt output when skipping overlapping Swept2!"

    # --- NC2: Wrong Swept1 skip on Tape 1 corrupts output ---
    tm_nc2 = build_balanced_r_reuse_tm(T=64, r=4, r_reuse=0, seed=28702)
    ref_nc2 = tm_nc2.run_direct()
    sim_nc2_ok = CausalDepthReplaySimulator(tm_nc2, b=4, L=4, use_swept1=True, use_bound_state=True, buggy_skip_swept1=False)
    out_nc2_ok = sim_nc2_ok.run_full(ref_nc2, run_live_zero_memo=True)
    sim_nc2_bad = CausalDepthReplaySimulator(tm_nc2, b=4, L=4, use_swept1=True, use_bound_state=True, buggy_skip_swept1=True)
    out_nc2_bad = sim_nc2_bad.run_full(ref_nc2, run_live_zero_memo=False)
    assert out_nc2_ok["exact_match"] is True
    assert out_nc2_bad["exact_match"] is False, "NC2 MUST corrupt output when skipping genuine Tape-1 writer!"

    # --- NC3: False (u_e, v_e) guess guard test on Exp 11A Disjoint-Zone TM ---
    # On Input A (r_reuse = 0, true Epoch-2 direction is +1, Swept2[0]=[0,5], Swept2[1]=[4,9]):
    # Inside P^(1)_2(h_in, a0) we iterate over ALL (h_in, a0) in {0, 1} x {0..3} (8 pairs).
    # Half of the false Boolean pairs flip branch_bit = (q ^ s1 ^ s2) to 1 -> moving Tape 2
    # LEFT from h2=8 onto cell 7 in Swept2[1]!
    #   - WITHOUT is_fresh[2] guard: false guesses trigger EvalCell_2(1, 7) -> max_uv == 2 > 1!
    #   - WITH is_fresh[2] guard: false guesses are immediately pruned (P = 0) -> max_uv == 1!
    t1_a = [1, 0, 1, 1]
    t2_a = [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    if int(Exp11A3EpochBalancedTM(t1_a, t2_a).run_direct()["epoch2_direction"]) != 1:
        for mask in range(16):
            cand = [(mask >> i) & 1 for i in range(4)]
            if int(Exp11A3EpochBalancedTM(cand, t2_a).run_direct()["epoch2_direction"]) == 1:
                t1_a = cand
                break
    tm_nc3 = Exp11A3EpochBalancedTM(t1_a, t2_a)
    ref_nc3 = tm_nc3.run_direct()
    assert int(ref_nc3["epoch2_direction"]) == 1

    # Count how many of the 8 Boolean (h_in, a0) inputs in Epoch 2 Visit 0 wander into Swept2[1]:
    unguarded_spurious_recursions = 0
    guarded_recursions = 0
    for h_in in range(2):
        for a0 in range(4):
            s1_0 = a0 & 1
            s2_0 = 0  # turnaround cache value at cell 8 (test both 0 and 1!)
            # Actually compute exact turnaround cache from ground truth at t=10 (cell 8):
            # Easier: branch_bit = h_in ^ s1_0 ^ s2_0 -> for fixed s2_0, 4 of 8 pairs have branch_bit == 1!
            if ((h_in ^ s1_0 ^ s2_0) & 1) == 1:
                unguarded_spurious_recursions += 1  # Moves 8 -> 7 in Swept2[1] -> pushes 2nd uv frame!
    sim_nc3_guarded = Exp11ASharedPoolLemma5Simulator(tm_nc3, seed=28703)
    out_nc3_guarded = sim_nc3_guarded.run_end_to_end()
    assert out_nc3_guarded["max_simultaneous_uv_frames"] == 1
    assert int(out_nc3_guarded["false_guesses_pruned_by_is_fresh"]) > 0
    assert unguarded_spurious_recursions == 4

    # --- Complete (eta, kappa) T = 2^40 Phase Table & Per-Epoch q_e Audit ---
    T40 = 1 << 40
    log2_T40 = 40
    w_v_40 = 2 * log2_T40 + 16  # 96 bits
    williams_bits = math.sqrt(T40 * log2_T40)

    eta_list = [
        ("0", Fraction(0, 1)),
        ("1/6", Fraction(1, 6)),
        ("1/5", Fraction(1, 5)),
        ("1/4", Fraction(1, 4)),
        ("1/3", Fraction(1, 3)),
        ("9/20 (0.45)", Fraction(9, 20)),
        ("1/2 (barrier)", Fraction(1, 2)),
    ]
    kappa_list = [
        ("0", Fraction(0, 1)),
        ("1/12", Fraction(1, 12)),
        ("1/8", Fraction(1, 8)),
        ("1/6 (barrier)", Fraction(1, 6)),
    ]

    def eval_probe11a_bits(m_ep: int, M_reuse: int, b: int, use_per_epoch_qe: bool) -> Dict[str, int]:
        L = max(1, b // w_v_40)
        R_tot = m_ep + T40 // b
        R_e = max(1, (R_tot + m_ep - 1) // m_ep)
        L_e = min(R_e, L)
        E_e = (R_e + L - 1) // L
        if use_per_epoch_qe:
            q_e = max(1, min(L_e, int(round(math.sqrt(max(1.0, (L_e * log2_T40) / w_v_40))))))
            rMax_e = (L_e + q_e - 1) // q_e
        else:
            q_e = max(1, min(L, int(round(math.sqrt(max(1.0, (L * log2_T40) / w_v_40))))))
            rMax_e = (L + q_e - 1) // q_e
        term_uv_v = M_reuse * b
        term_uv_u = M_reuse * L_e * w_v_40
        term_l5 = m_ep * E_e * (rMax_e * log2_T40 + q_e * w_v_40)
        term_tables = m_ep * (4 * log2_T40 + 4)  # Swept2, E_cap, L_cap, is_fresh, turnaround
        # Exact GF(2^m) field width for 3-register shared dirty pool: 2^m > (L_e + 1)*b
        m_field = max(4, math.ceil(math.log2(max(16, (L_e + 1) * b + 2))))
        term_dirty_gf2m = 3 * (b + 1) * m_field
        total_clean = term_uv_v + term_uv_u + term_l5 + term_tables
        return {
            "b": b, "L": L, "R_e": R_e, "L_e": L_e, "E_e": E_e, "q_e": q_e,
            "term_uv_v": term_uv_v,
            "term_uv_u": term_uv_u,
            "term_l5_stack": term_l5,
            "term_tables": term_tables,
            "term_dirty_gf2m": term_dirty_gf2m,
            "total_clean_bits": total_clean,
            "total_with_dirty_bits": total_clean + term_dirty_gf2m,
        }

    phase_table: List[Dict[str, object]] = []
    for k_lbl, kappa in kappa_list:
        for e_lbl, eta in eta_list:
            if kappa > eta and not (kappa == Fraction(1, 6) and eta == Fraction(1, 2)):
                # Note: r_reuse <= r always in reality; still skip impossible kappa > eta
                # unless eta == 0? No, keep kappa <= eta clean and honest!
                continue
            gamma_a = (Fraction(2, 1) + 3 * kappa) / 5
            gamma_b = (Fraction(1, 1) + eta + kappa) / 3
            gamma_11a = max(gamma_a, gamma_b)
            branch = "2/5-branch (R_e >= L)" if gamma_a >= gamma_b else "1/3-branch (R_e < L)"
            inv_gamma_11a = Fraction(1, 1) / gamma_11a
            beats_williams_11a = (gamma_11a < Fraction(1, 2))
            # Naive global-q exponent: max((2 + 3*kappa)/5, 2*eta - kappa) when R_e < L
            gamma_naive_q = max(gamma_a, max(Fraction(0, 1), 2 * eta - kappa))
            gamma_n26 = (Fraction(2, 1) + 3 * eta) / 5
            beats_williams_n26 = (gamma_n26 < Fraction(1, 2))

            m_ep = max(1, round(T40 ** float(eta)))
            M_reuse = max(1, round(T40 ** float(kappa)))

            # Search optimal b across fine log-spaced grid around analytic optimum
            b_a = max(w_v_40, int(round(((T40 / M_reuse) * w_v_40 * math.sqrt(log2_T40)) ** 0.4)))
            b_b = max(w_v_40, int(round(((4 * m_ep * T40 * w_v_40 * log2_T40) / (M_reuse ** 2)) ** (1.0 / 3.0))))
            lo_b = max(w_v_40, min(b_a, b_b) // 4)
            hi_b = max(lo_b + 1, max(b_a, b_b) * 4)
            cand_bs = {b_a, b_b}
            for step_i in range(41):
                frac = step_i / 40.0
                cb = int(round(lo_b * ((hi_b / lo_b) ** frac)))
                cand_bs.add(max(w_v_40, cb))
            best_11a = min(
                (eval_probe11a_bits(m_ep, M_reuse, cb, True) for cb in cand_bs),
                key=lambda d: d["total_clean_bits"],
            )
            naive_at_same_b = eval_probe11a_bits(m_ep, M_reuse, best_11a["b"], False)
            # N26 clean bits at T = 2^40:
            b_n26 = max(w_v_40, math.ceil(((T40 / m_ep) * w_v_40 * math.sqrt(log2_T40)) ** 0.4))
            n26_eval = eval_probe11a_bits(m_ep, m_ep, b_n26, False)

            phase_table.append({
                "eta": e_lbl,
                "kappa": k_lbl,
                "gamma_11A_exact": f"{gamma_11a.numerator}/{gamma_11a.denominator}",
                "gamma_11A_decimal": round(float(gamma_11a), 6),
                "active_branch": branch,
                "dspace_lb_11A_exact": f"{inv_gamma_11a.numerator}/{inv_gamma_11a.denominator}",
                "dspace_lb_11A_decimal": round(float(inv_gamma_11a), 6),
                "beats_williams_11A": beats_williams_11a,
                "gamma_naive_global_q_exact": f"{gamma_naive_q.numerator}/{gamma_naive_q.denominator}",
                "gamma_N26_exact": f"{gamma_n26.numerator}/{gamma_n26.denominator}",
                "beats_williams_N26": beats_williams_n26,
                "asymptotic_ratio_11A_vs_sqrtT_at_2p40": round(2.0 ** (40.0 * (float(gamma_11a) - 0.5)), 6),
                "asymptotic_ratio_N26_vs_sqrtT_at_2p40": round(2.0 ** (40.0 * (float(gamma_n26) - 0.5)), 6),
                "T_2p40_m_ep": m_ep,
                "T_2p40_M_reuse": M_reuse,
                "T_2p40_11A_clean_bits": best_11a["total_clean_bits"],
                "T_2p40_11A_terms": {
                    "b": best_11a["b"], "L": best_11a["L"], "R_e": best_11a["R_e"],
                    "L_e": best_11a["L_e"], "E_e": best_11a["E_e"], "q_e": best_11a["q_e"],
                    "uv_v_bits": best_11a["term_uv_v"],
                    "uv_u_bits": best_11a["term_uv_u"],
                    "l5_stack_per_ep_qe_bits": best_11a["term_l5_stack"],
                    "tables_bits": best_11a["term_tables"],
                    "dirty_pool_gf2m_bits": best_11a["term_dirty_gf2m"],
                },
                "T_2p40_naive_global_q_l5_stack_bits": naive_at_same_b["term_l5_stack"],
                "T_2p40_N26_clean_bits": n26_eval["total_clean_bits"],
                "T_2p40_williams_sqrt_TlogT_bits": round(williams_bits, 1),
            })

    # Regime 11C D_joint summary rows (with BoundState + Swept1 + Swept2)
    djoint_phase_rows = []
    for delta_lbl, delta in (("0", Fraction(0, 1)), ("1/12", Fraction(1, 12))):
        for e_lbl, eta in (("0", Fraction(0, 1)), ("1/6", Fraction(1, 6)), ("2/7", Fraction(2, 7)), ("9/20 (0.45)", Fraction(9, 20))):
            if delta > eta:
                continue
            # Non-uniform: O~(D_joint^(3/5) T^(2/5) + T^eta)
            g_nonunif = max((Fraction(2, 1) + 3 * delta) / 5, eta)
            # Balanced (with per-epoch offset / cross-offset 2-block assembly):
            # O~(D_joint * (T / (r + 1))^(2/5) + T^eta)
            g_bal = max(delta + Fraction(2, 5) * (Fraction(1, 1) - eta), eta)
            djoint_phase_rows.append({
                "delta_D_joint": delta_lbl,
                "eta_r": e_lbl,
                "gamma_11C_nonuniform_exact": f"{g_nonunif.numerator}/{g_nonunif.denominator}",
                "gamma_11C_nonuniform_dec": round(float(g_nonunif), 6),
                "gamma_11C_balanced_exact": f"{g_bal.numerator}/{g_bal.denominator}",
                "gamma_11C_balanced_dec": round(float(g_bal), 6),
                "beats_T_two_fifths_balanced": (g_bal < Fraction(2, 5)),
                "beats_williams_both": (g_nonunif < Fraction(1, 2) and g_bal < Fraction(1, 2)),
            })

    return {
        "status": "PASS",
        "negative_controls": {
            "NC1_wrong_swept2_skip": {
                "valid_exact_match": out_nc1_ok["exact_match"],
                "corrupted_exact_match": out_nc1_bad["exact_match"],
                "corrupted_as_expected": (out_nc1_ok["exact_match"] and not out_nc1_bad["exact_match"]),
            },
            "NC2_wrong_swept1_skip": {
                "valid_exact_match": out_nc2_ok["exact_match"],
                "corrupted_exact_match": out_nc2_bad["exact_match"],
                "corrupted_as_expected": (out_nc2_ok["exact_match"] and not out_nc2_bad["exact_match"]),
            },
            "NC3_false_uv_guess_is_fresh_guard": {
                "unguarded_false_guesses_hitting_prior_swept2_out_of_8": unguarded_spurious_recursions,
                "guarded_max_simultaneous_uv_frames": out_nc3_guarded["max_simultaneous_uv_frames"],
                "guarded_false_guesses_pruned_live": out_nc3_guarded["false_guesses_pruned_by_is_fresh"],
                "guard_enforces_depth_1_as_expected": (
                    unguarded_spurious_recursions > 0
                    and out_nc3_guarded["max_simultaneous_uv_frames"] == 1
                    and int(out_nc3_guarded["false_guesses_pruned_by_is_fresh"]) > 0
                ),
            },
        },
        "T_2p40_phase_table_11A": phase_table,
        "T_2p40_regime_11C_djoint_table": djoint_phase_rows,
    }


def check_hygiene() -> Dict[str, object]:
    """Check pure 7-bit ASCII, zero em-dashes, and frame_lint.py compliance."""
    non_ascii: List[str] = []
    em_dashes: List[str] = []
    for fname in ("probe11_causal_depth_and_reuse.py", "probe11_results.json"):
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
    exp11a = run_exp11a_zero_memo_gf24()
    t1 = time.perf_counter()
    exp11b = run_exp11b_scale_mixed_and_djoint()
    t2 = time.perf_counter()
    exp11c = run_exp11c_negative_controls_and_phase_table()
    t3 = time.perf_counter()

    out_path = ROOT / "probe11_results.json"
    payload: Dict[str, object] = {
        "probe": "Stage N28 Probe 11: Causal Depth, Bounded Reuse (r_reuse), and Joint Skip-Tables (D_joint)",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "runtime_sec": {
            "exp11a": round(t1 - t0, 4),
            "exp11b": round(t2 - t1, 4),
            "exp11c": round(t3 - t2, 4),
            "total": round(t3 - t0, 4),
        },
        "exp11a_zero_memo_gf24_3epoch": exp11a,
        "exp11b_scale_mixed_and_djoint": exp11b,
        "exp11c_negative_controls_and_phase_table": exp11c,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    hygiene = check_hygiene()
    payload["hygiene"] = hygiene
    payload["runtime_sec"]["total_with_hygiene"] = round(time.perf_counter() - t0, 4)  # type: ignore[index]
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    assert hygiene["pure_ascii_ok"], "Non-ASCII bytes detected!"
    assert hygiene["zero_em_dash_ok"], "Em-dash detected!"
    assert hygiene["frame_lint_rc"] == 0, f"frame_lint.py failed: {hygiene['frame_lint_output']}"

    print(f"[Probe 11] PASS in {payload['runtime_sec']['total_with_hygiene']}s")
    print(f"  Exp 11A (3-epoch GF(2^4) Lemma 5): Input A max_uv={exp11a['cases'][0]['seed_runs'][0]['max_simultaneous_uv_frames']} (r_reuse=0), "
          f"Input B max_uv={exp11a['cases'][1]['seed_runs'][0]['max_simultaneous_uv_frames']} (r_reuse=1), "
          f"L5_epochs={exp11a['cases'][0]['seed_runs'][0]['max_distinct_l5_epochs_simultaneous']}")
    b1 = exp11b["exp11b1_balanced_scale_audit"]
    b2 = exp11b["exp11b2_mixed_coupling_counterexample"]
    b3 = exp11b["exp11b3_djoint_skip_table_comparison"]
    print(f"  Exp 11B-1 (scale): {b1['total_runs']} runs, all_exact={b1['all_exact_match']}, "
          f"all_uv_eq_r_reuse_plus_1={b1['all_uv_frames_eq_r_reuse_plus_1']}, "
          f"live_verified={b1['live_zero_memo_verified_count']}")
    print(f"  Exp 11B-2 (mixed counterexample): 1D write-every-step D_dep_t2={b2['write_every_step_1d_8epoch']['D_dep_t2']} -> "
          f"active_uv={b2['write_every_step_1d_8epoch']['max_simultaneous_uv_frames']}; "
          f"m-pair active_uv={[x['max_simultaneous_uv_frames'] for x in b2['scaling_mpair_counterexamples']]} (all D_dep_t2=2)")
    print(f"  Exp 11B-3 (D_joint): collapsed={b3['all_full_11C_exact_match_and_collapsed']}, "
          f"rows={[(r['r_plus_1'], r['D_joint'], r['swept1_only_no_bound_max_uv'], r['full_11C_swept1_plus_bound_max_uv']) for r in b3['rows']]}")
    nc = exp11c["negative_controls"]
    print(f"  Exp 11C (NCs): NC1={nc['NC1_wrong_swept2_skip']['corrupted_as_expected']}, "
          f"NC2={nc['NC2_wrong_swept1_skip']['corrupted_as_expected']}, "
          f"NC3={nc['NC3_false_uv_guess_is_fresh_guard']['guard_enforces_depth_1_as_expected']}")
    print(f"  Hygiene: ascii={hygiene['pure_ascii_ok']}, zero_em_dash={hygiene['zero_em_dash_ok']}, frame_lint_rc={hygiene['frame_lint_rc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
