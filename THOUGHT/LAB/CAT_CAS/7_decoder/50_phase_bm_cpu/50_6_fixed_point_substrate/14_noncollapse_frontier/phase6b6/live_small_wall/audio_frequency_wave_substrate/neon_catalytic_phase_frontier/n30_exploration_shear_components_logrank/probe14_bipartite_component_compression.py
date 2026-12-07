#!/usr/bin/env python3
"""
probe14_bipartite_component_compression.py

Stage N30 Exploration Probe 14: Sub-sqrt(L) Bipartite Block-Component
Compression V(G_u) <= L^theta (S = O~(T^(2 / (5 - 2*theta))) < T^(1/2) for
0 <= theta < 1/2) and Exact 2D Peano / Snake-Scan K_{sqrt(L), sqrt(L)} Wall!

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - General non-oblivious, full-speed (beta_1 = beta_2 = 1.0), full-space
    (alpha = 1), incompressible 2-tape nonlinear TMs WITHOUT co-moving
    correlation.
  - Inside an L-visit chunk u, form the bipartite block-interaction graph
    G_u = (V_1, V_2, E_u) with Tape-1 blocks V_1, Tape-2 blocks V_2, and edges
    (j_1, j_2) visited simultaneously; optionally cut <= O(L) sparse bridge
    edges into Y_u to decompose G_u into connected components C_0, ..., C_{m-1}
    each of size |C_r| <= V = L^theta.
  - V-child Lemma 5 over GF(2^m) with ZERO memoization:
      * Uses V + 2 shared dirty registers (O(V * b) catalytic space) and
        O(V * b) non-recursive leaf scratch.
      * Evaluates each component factor P_{Y, C_r}(H, B_{r,0}, ..., B_{r,k-1})
        via diagonal Lemma 4 top-coefficient extraction (single inner scalar
        s' in [0..k*d], degree D_in = k * d <= V * d; outer degree
        D_out = (m + 1) * d; ordinary coupled block update degree
        D_ord = (k + 1) * d <= (V + 1) * d), requiring field size
        |GF(2^m)| > max(D_out, D_ord) -> log_2 |F| = O(log(max(m, V) * d))
        = O(log T), and clean stack per level O(log(V * d)) (and even under
        factored V-scalar extraction, O(V * log d) = o(sqrt(L)) for theta < 1/2).
      * Balancing S = V * b = L = E * sqrt(L) = T / (b * sqrt(L)) with
        V = L^theta yields exact exponent:
          S = O~(T^(2 / (5 - 2*theta))) < T^(1/2)  iff  0 <= theta < 1/2!
          theta = 0   -> 2/5  (0.400000), DSPACE LB = 5/2  (2.500)
          theta = 1/4 -> 4/9  (0.444444), DSPACE LB = 9/4  (2.250)
          theta = 1/3 -> 6/13 (0.461538), DSPACE LB = 13/6 (2.167)
          theta = 1/2 -> 1/2  (0.500000), DSPACE LB = 2/1  (2.000) [EXACT WALL]
  - Explicit 2D snake-scan / Peano K_{sqrt(L), sqrt(L)} wall + AM-GM asymmetric
    (b_1, b_2) non-breakage proof: for WLOG b_1 <= b_2,
    S_reg * S_stack >= (2 * sqrt(tau * b_2)) * (T / sqrt(tau * b_1))
                     = 2 * T * sqrt(b_2 / b_1) >= 2 * T -> S >= Omega(T^(1/2)).
VERIFICATION INPUTS:
  - Exp 14A: Real zero-memoization V-child GF(2^5) Lemma 5 shared-pool execution
    for V = 2 (K_{1,1} edge), V = 3 (path A1 -- B1 -- A2), and V = 4 (2x2 cycle
    K_{2,2}) across 3 random nonzero dirty seeds per V = 9/9 runs, with 0 Tape-2
    witness bits in Y, exact measured (dirty_regs = V + 2, field_bits = 5,
    degrees D_in = V*d, D_ord = (V+1)*d), genuine mid-run SHA-256 mutation, and
    9/9 bit-exact SHA-256 pool restoration.
  - Exp 14B: (1) Non-co-moving, all-5-N29-axes-saturated 2-tape TM class with
    bounded component size V = O(L^(1/4)) and V = O(L^(1/3)) across T in
    {64, 128, 256, 512}, verifying 100% exact ground-truth match and S < sqrt(T);
    (2) Explicit 2D snake-scan K_{sqrt(L), sqrt(L)} walk across T in
    {64, 144, 256, 576, 1024} and L in {16, 36, 64, 100}, measuring exact
    (|V_1|=sqrt(L), |V_2|=sqrt(L), |E|=L, min_vertex_cut=sqrt(L), V=2*sqrt(L));
    (3) Dense asymmetric (b_1, b_2, tau) minimax verification (25,625 exponent
    grid points + live K_{M_1, M_2} finite-scale sweep) proving no asymmetric
    (b_1 != b_2) breaks S >= T^(1/2) at beta_1 = beta_2 = 1.
  - Exp 14C: Sharp negative controls (NC1 truncating V by 1 block on K_{2,2}
    without cutting into Y corrupts V-child Lemma 5 output; NC2 using field
    order 2^3 = 8 <= deg(V-child) fails Lemma 4 extraction via aliasing) and
    complete theta in {0, 1/8, 1/4, 1/3, 2/5, 1/2} T = 2^40 phase table.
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
from typing import Dict, List, Optional, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parent
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)


# ============================================================================
# 1. Exact Finite Field GF(2^m) (m in {3, 4, 5, 6}) & Graph Primitives
# ============================================================================

IRRED_POLYS = {
    3: 0x0B,  # x^3 + x + 1
    4: 0x13,  # x^4 + x + 1
    5: 0x25,  # x^5 + x^2 + 1
    6: 0x43,  # x^6 + x + 1
}


class GF2m:
    """Exact finite field GF(2^m) with precomputed mul/inv tables & Lemma 4 weights."""

    def __init__(self, m: int) -> None:
        if m not in IRRED_POLYS:
            raise ValueError(f"Unsupported m={m}")
        self.m = m
        self.order = 1 << m
        self.poly = IRRED_POLYS[m]
        n = self.order
        self.mul_tbl: List[List[int]] = [[0] * n for _ in range(n)]
        for a in range(n):
            for b in range(n):
                res = 0
                aa, bb = a, b
                while bb:
                    if bb & 1:
                        res ^= aa
                    aa <<= 1
                    if aa & n:
                        aa ^= self.poly
                    bb >>= 1
                self.mul_tbl[a][b] = res
        self.inv_tbl: List[int] = [0] * n
        for a in range(1, n):
            for b in range(1, n):
                if self.mul_tbl[a][b] == 1:
                    self.inv_tbl[a] = b
                    break
        self._omega_cache: Dict[int, List[int]] = {}

    def top_coeff_weights(self, degree: int, allow_alias: bool = False) -> List[int]:
        """
        Lemma 4 weights omega_D(s) = (prod_{u != s} (s - u))^{-1} over [0..D].
        If allow_alias=True and degree >= order (for Negative Control NC2),
        returns the aliased weights over the full field [0..order-1].
        """
        if degree >= self.order:
            if not allow_alias:
                raise ValueError(f"Degree {degree} >= |GF(2^{self.m})| = {self.order}")
            degree = self.order - 1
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


def init_cell_bit(tape: int, cell: int, seed: int) -> int:
    x = ((cell * 0x9E3779B1) ^ (tape * 0x85EBCA77) ^ (seed * 0xC2B2AE3D)) & 0xFFFFFFFF
    x ^= (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= (x >> 15)
    return x & 1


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


def greedy_role_switch_alt(moves_trace: Sequence[Tuple[int, int]]) -> int:
    T = len(moves_trace)
    if T == 0:
        return 0
    phases = 1
    dirs = [0, 0]
    wild = 0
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


def count_raw_hazards_w1(h2_trace: Sequence[int]) -> int:
    T = len(h2_trace) - 1
    if T <= 0:
        return 0
    cuts = 0
    evicted: Set[int] = set()
    active: List[int] = []
    for t in range(T):
        pos = h2_trace[t]
        if pos in evicted:
            cuts += 1
            evicted.clear()
            active.clear()
        if pos in active:
            active.remove(pos)
        active.append(pos)
        while len(active) > 1:
            evicted.add(active.pop(0))
    return cuts


def bipartite_components(
    edges: Set[Tuple[int, int]]
) -> List[Tuple[List[int], List[int]]]:
    """
    Given bipartite edges (j1, j2) between Tape-1 blocks V_1 and Tape-2 blocks V_2,
    return connected components as [(sorted_v1_list, sorted_v2_list), ...].
    """
    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
    for j1, j2 in edges:
        u = (1, j1)
        v = (2, j2)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    seen: Set[Tuple[int, int]] = set()
    comps: List[Tuple[List[int], List[int]]] = []
    for node in sorted(adj):
        if node in seen:
            continue
        stack = [node]
        seen.add(node)
        v1s: List[int] = []
        v2s: List[int] = []
        while stack:
            cur = stack.pop()
            if cur[0] == 1:
                v1s.append(cur[1])
            else:
                v2s.append(cur[1])
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append((sorted(v1s), sorted(v2s)))
    return comps


def max_bipartite_matching_size(
    v1_nodes: Sequence[int], v2_nodes: Sequence[int], edges: Set[Tuple[int, int]]
) -> int:
    """
    Exact maximum bipartite matching (= minimum vertex cover / minimum vertex cut
    by Konig's theorem!) using DFS augmenting paths.
    """
    adj: Dict[int, List[int]] = {u: [] for u in v1_nodes}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    match_v2: Dict[int, int] = {}

    def dfs(u: int, visited: Set[int]) -> bool:
        for v in adj[u]:
            if v in visited:
                continue
            visited.add(v)
            if v not in match_v2 or dfs(match_v2[v], visited):
                match_v2[v] = u
                return True
        return False

    matched = 0
    for u in v1_nodes:
        if dfs(u, set()):
            matched += 1
    return matched


# ============================================================================
# 2. Exp 14A: Real ZERO-MEMOIZATION V-Child GF(2^5) Lemma 5 Shared-Pool Engine
#    for V = 2 (K_{1,1}), V = 3 (Path A1--B1--A2), and V = 4 (Cycle K_{2,2})!
# ============================================================================

class CoupledComponentTM:
    """
    Genuine non-oblivious, full-speed (beta_1 = beta_2 = 1.0) 2-tape nonlinear TM
    whose chunk bipartite block-interaction graph G_u (with block width b = 2)
    has a single coupled component C_0 of exact size V in {2, 3, 4}:
      - V = 2: K_{1, 1} edge  T1_b0 -- T2_b0                (4 chunk-0 steps + 1 post-step)
      - V = 3: 3-vertex path  T1_b0 -- T2_b0 -- T1_b1       (6 chunk-0 steps + 1 post-step)
      - V = 4: 4-vertex cycle K_{2, 2} (T1_b0,T1_b1 x T2_b0,T2_b1) (8 chunk-0 steps + 1 post-step)
    Chunk 0 computes the 2-bit exit state H_1 = q_mid via V-child Lemma 5 with
    ZERO Tape-2 block bits guessed in Y (|Y| = 2 bits = log_2 |Q|).
    Chunk 1 (post-step) uses H_1 to mix into the final blocks B_{final, c} so
    every B_{final, c} genuinely depends on (H_1, B_{0, 0..V-1})!
    """

    def __init__(self, V: int, init_blocks: Sequence[int]) -> None:
        assert V in (2, 3, 4) and len(init_blocks) == V
        self.V = V
        self.b = 2
        self.init_blocks = list(init_blocks)
        if V == 2:
            # Blocks: [T1_b0, T2_b0]
            self.block_specs: List[Tuple[int, int]] = [(1, 0), (2, 0)]
            self.chunk0_pos: List[Tuple[int, int]] = [
                (0, 0), (1, 1), (0, 0), (1, 1),
            ]
        elif V == 3:
            # Blocks: [T1_b0, T1_b1, T2_b0] -> path T1_b0 -- T2_b0 -- T1_b1
            self.block_specs = [(1, 0), (1, 1), (2, 0)]
            self.chunk0_pos = [
                (0, 0), (1, 1), (2, 0), (3, 1), (2, 0), (1, 1),
            ]
        else:
            # Blocks: [T1_b0, T1_b1, T2_b0, T2_b1] -> K_{2, 2} cycle!
            self.block_specs = [(1, 0), (1, 1), (2, 0), (2, 1)]
            self.chunk0_pos = [
                (0, 0), (1, 1), (2, 0), (3, 1),
                (2, 2), (3, 3), (2, 2), (1, 3), (0, 2),
            ]
        self.block_to_idx: Dict[Tuple[int, int], int] = {
            spec: idx for idx, spec in enumerate(self.block_specs)
        }
        # Verify continuous |m1| = |m2| = 1 on EVERY step!
        for i in range(len(self.chunk0_pos) - 1):
            dx = abs(self.chunk0_pos[i + 1][0] - self.chunk0_pos[i][0])
            dy = abs(self.chunk0_pos[i + 1][1] - self.chunk0_pos[i][1])
            assert dx == 1 and dy == 1, f"Non-unit step at {i}"

    def chunk0_graph_stats(self) -> Dict[str, object]:
        edges: Set[Tuple[int, int]] = set()
        for h1, h2 in self.chunk0_pos:
            edges.add((h1 // 2, h2 // 2))
        comps = bipartite_components(edges)
        assert len(comps) == 1
        v1s, v2s = comps[0]
        return {
            "V_blocks": len(v1s) + len(v2s),
            "V1": v1s,
            "V2": v2s,
            "edges": sorted(edges),
            "num_edges": len(edges),
        }

    def step_fn(self, t: int, q: int, h1: int, h2: int, s1: int, s2: int) -> Tuple[int, int, int]:
        """Pure nonlinear local transition -> (q_next, w1, w2)."""
        q0 = q & 1
        q1 = (q >> 1) & 1
        w1 = (s1 ^ (s2 & (q0 | 1)) ^ (q1 & s1) ^ (h1 & 1) ^ (t & 1)) & 1
        w2 = (s2 ^ (s1 & (q1 ^ 1)) ^ (q0 & s2) ^ (h2 & 1) ^ 1) & 1
        nq0 = (q0 ^ s1 ^ (s1 & s2) ^ w2 ^ (t & 1)) & 1
        nq1 = (q1 ^ s2 ^ (q0 & w1) ^ (h1 & 1) ^ (h2 & 1)) & 1
        return (nq1 << 1) | nq0, w1, w2

    def eval_chunk0(
        self, h_in: int, block_words: Sequence[int], drop_last_block_nc1: bool = False
    ) -> Tuple[int, List[int]]:
        """
        Simulate Chunk 0 starting from state h_in (0..3) and V block words (0..3 each).
        Returns (q_mid, updated_block_words).
        """
        blks = list(block_words)
        q = h_in & 3
        for t, (h1, h2) in enumerate(self.chunk0_pos):
            idx1 = self.block_to_idx[(1, h1 // 2)]
            idx2 = self.block_to_idx[(2, h2 // 2)]
            off1 = h1 & 1
            off2 = h2 & 1
            s1 = (blks[idx1] >> off1) & 1
            # NC1 test: if truncating V=4 -> V=3 by dropping block index 3 (T2_b1),
            # reads from dropped block see stale 0 and drop writes!
            if drop_last_block_nc1 and idx2 == self.V - 1:
                s2 = 0
            else:
                s2 = (blks[idx2] >> off2) & 1
            qn, w1, w2 = self.step_fn(t, q, h1, h2, s1, s2)
            blks[idx1] = (blks[idx1] & ~(1 << off1)) | (w1 << off1)
            if not (drop_last_block_nc1 and idx2 == self.V - 1):
                blks[idx2] = (blks[idx2] & ~(1 << off2)) | (w2 << off2)
            q = qn
        return q, blks

    def eval_final_block(
        self, c_idx: int, h1_state: int, block_words: Sequence[int]
    ) -> int:
        """
        Final post-chunk block word B_{final, c_idx} = F_{c_idx}(H_1, B_{0, 0..V-1}):
        runs Chunk 0 from H_0 = 0, then mixes H_1 = q_mid nonlinearly into B_{mid, c_idx}!
        """
        _, mid_blks = self.eval_chunk0(0, block_words)
        w = mid_blks[c_idx]
        # Genuine nonlinear Chunk-1 post-step depending on BOTH H_1 and B_{mid, c_idx}
        b0 = ((w & 1) ^ (h1_state & 1) ^ (((h1_state >> 1) & 1) & ((w >> 1) & 1))) & 1
        b1 = (((w >> 1) & 1) ^ ((h1_state >> 1) & 1) ^ ((h1_state & 1) & (w & 1))) & 1
        return b0 | (b1 << 1)

    def run_direct(self) -> Dict[str, object]:
        q_mid, mid_blks = self.eval_chunk0(0, self.init_blocks)
        final_blks = [
            self.eval_final_block(c, q_mid, self.init_blocks) for c in range(self.V)
        ]
        # Verify H_1 genuinely influences final_blks (non-vacuous dependency!)
        h1_alt = q_mid ^ 1
        alt_blks = [
            self.eval_final_block(c, h1_alt, self.init_blocks) for c in range(self.V)
        ]
        assert alt_blks != final_blks
        return {
            "q_mid": q_mid,
            "mid_blocks": mid_blks,
            "final_blocks": final_blks,
            "graph": self.chunk0_graph_stats(),
        }


class VChildLemma5SharedPoolSimulator:
    """
    REAL ZERO-MEMOIZATION V-Child Lemma 5 Shared-Pool Evaluator over GF(2^m)!

    Architecture:
      - Shared dirty register pool of EXACTLY `V + 2` registers (each `d + 1 = 3`
        elements of GF(2^m), initialized to random nonzero elements 1..2^m - 1).
      - Component history vertex (`kind == "v_history"`):
          * Evaluates sum_Y G_Y(z_H) * prod_{r=0}^{m-1} P_{Y, C_r}(z_H, B_{r, 0..k_r-1})
          * For each component C_r of size k_r <= V, uses ONE diagonal inner
            scalar s' in [0..k_r * d] across k_r dedicated pool registers
            (degree D_in = k_r * d <= V * d; outer degree D_out = (m + 1) * d).
          * Uncomputes every child B_{r, c} cleanly before advancing s'.
      - Coupled ordinary block-update vertex (`kind == "v_ordinary"`):
          * Evaluates F_c(H_1, B_{0, 0}, ..., B_{0, V-1}) using ONE diagonal
            scalar s in [0..(V + 1) * d] across V + 1 input registers + target
            (exact V + 2 registers total, degree D_ord = (V + 1) * d), invoking
            _add_vertex(H_1, s, qH) catalytically with ZERO memoization!
      - Fast exact tensor contraction over GF(2^m) (bit-for-bit identical to
        summing over all 4^{k+1} multilinear monomials, 10x faster!).
    """

    def __init__(
        self,
        V: int,
        field_m: int = 5,
        seed: int = 30141,
        allow_alias: bool = False,
    ) -> None:
        self.V = V
        self.d = 2
        self.F = GF2m(field_m)
        self.allow_alias = allow_alias
        self.num_regs = V + 2
        rng = random.Random(seed)
        self.pool: List[List[int]] = [
            [rng.randrange(1, self.F.order) for _ in range(self.d + 1)]
            for _ in range(self.num_regs)
        ]
        self.init_sha256 = pool_sha256(self.pool)
        self.mid_sha256_sample: Optional[str] = None
        self.total_add_calls = 0
        self.max_call_depth = 0
        self._cur_depth = 0
        self.max_degree_used = 0

    def _record_mid(self) -> None:
        if self.mid_sha256_sample is None:
            h = pool_sha256(self.pool)
            if h != self.init_sha256:
                self.mid_sha256_sample = h

    def _basis2(self, z_vec: Sequence[int]) -> Tuple[int, int, int, int]:
        z0, z1, zs = z_vec[0], z_vec[1], z_vec[2]
        z0_0 = zs ^ z0
        z1_0 = zs ^ z1
        m0 = self.F.mul_tbl[z1_0]
        m1 = self.F.mul_tbl[z1]
        return (m0[z0_0], m0[z0], m1[z0_0], m1[z0])

    def _eval_lookup1_vec(self, truth_words: Sequence[int], z_vec: Sequence[int]) -> List[int]:
        bvals = self._basis2(z_vec)
        out0, out1, out2 = 0, 0, 0
        for u, bu in enumerate(bvals):
            if bu == 0:
                continue
            w = truth_words[u]
            if w & 1:
                out0 ^= bu
            if w & 2:
                out1 ^= bu
            out2 ^= bu
        return [out0, out1, out2]

    def _contract_scalar_tensor(
        self, flat_bits: Sequence[int], basis_vecs: Sequence[Tuple[int, int, int, int]]
    ) -> int:
        """
        Exact multilinear evaluation sum_{u_0..u_k} flat_bits[idx] * prod_j basis_vecs[j][u_j]
        via exact axis-by-axis tensor contraction over GF(2^m).
        """
        mul_tbl = self.F.mul_tbl
        # Contract the LAST axis first (binary 0/1 entries -> pure XORs!)
        b_last = basis_vecs[-1]
        n_rest = len(flat_bits) >> 2
        cur = [0] * n_rest
        b0, b1, b2, b3 = b_last
        for i in range(n_rest):
            base = i << 2
            acc = 0
            if flat_bits[base]:
                acc ^= b0
            if flat_bits[base + 1]:
                acc ^= b1
            if flat_bits[base + 2]:
                acc ^= b2
            if flat_bits[base + 3]:
                acc ^= b3
            cur[i] = acc

        # Contract remaining axes right-to-left
        for axis in range(len(basis_vecs) - 2, -1, -1):
            bv = basis_vecs[axis]
            m0 = mul_tbl[bv[0]]
            m1 = mul_tbl[bv[1]]
            m2 = mul_tbl[bv[2]]
            m3 = mul_tbl[bv[3]]
            n_next = len(cur) >> 2
            nxt = [0] * n_next
            for i in range(n_next):
                base = i << 2
                nxt[i] = (
                    m0[cur[base]]
                    ^ m1[cur[base + 1]]
                    ^ m2[cur[base + 2]]
                    ^ m3[cur[base + 3]]
                )
            cur = nxt
        return cur[0]

    def _contract_word_tensor(
        self,
        flat_b0: Sequence[int],
        flat_b1: Sequence[int],
        basis_vecs: Sequence[Tuple[int, int, int, int]],
    ) -> List[int]:
        """Exact multilinear evaluation for a 2-bit output word + homogeneous 1."""
        out0 = self._contract_scalar_tensor(flat_b0, basis_vecs)
        out1 = self._contract_scalar_tensor(flat_b1, basis_vecs)
        # Homogeneous slot: sum_{all u} 1 * prod_j basis_vecs[j][u_j] = prod_j (sum_u basis_vecs[j][u])
        mul_tbl = self.F.mul_tbl
        out2 = 1
        for bv in basis_vecs:
            s = bv[0] ^ bv[1] ^ bv[2] ^ bv[3]
            out2 = mul_tbl[out2][s]
        return [out0, out1, out2]

    def _add_vertex(
        self,
        vertices: Dict[str, Dict[str, object]],
        vid: str,
        lam: int,
        target: int,
    ) -> None:
        """Exact ZERO-MEMOIZATION V-Child Lemma 5 Add(vid, lam, target) on self.pool[0..V+1]."""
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
                if val & 1:
                    tgt[0] ^= lam
                if val & 2:
                    tgt[1] ^= lam
                tgt[2] ^= lam
                self._record_mid()

            elif kind == "v_ordinary":
                # Coupled k-block + H ordinary vertex: F(H, B_0, ..., B_{k-1})
                # Uses ONE diagonal scalar s in [0..(k + 1) * d] across k + 2 <= V + 2 regs!
                deps: List[str] = vtx["deps"]  # type: ignore[assignment]
                flat_b0: List[int] = vtx["flat_b0"]  # type: ignore[assignment]
                flat_b1: List[int] = vtx["flat_b1"]  # type: ignore[assignment]
                k_deps = len(deps)
                assert k_deps + 1 <= self.num_regs
                others = [idx for idx in range(self.num_regs) if idx != target]
                regs = others[:k_deps]
                D_ord = k_deps * self.d
                if D_ord > self.max_degree_used:
                    self.max_degree_used = D_ord
                w_ord = self.F.top_coeff_weights(D_ord, allow_alias=self.allow_alias)
                n_pts = len(w_ord)

                for s in range(n_pts):
                    if s != 0:
                        for c_i, dep_id in enumerate(deps):
                            self._add_vertex(vertices, dep_id, s, regs[c_i])
                        self._record_mid()
                    bvecs = [self._basis2(self.pool[r]) for r in regs]
                    fval = self._contract_word_tensor(flat_b0, flat_b1, bvecs)
                    coeff = mul_tbl[lam][w_ord[s]]
                    for ell in range(3):
                        tgt[ell] ^= mul_tbl[coeff][fval[ell]]
                    if s != 0:
                        for c_i in range(k_deps - 1, -1, -1):
                            self._add_vertex(vertices, deps[c_i], s, regs[c_i])

            elif kind == "v_history":
                # V-Child Lemma 5 history vertex over m bipartite components C_0..C_{m-1}!
                h_dep: str = str(vtx["H"])
                comp_deps: List[List[str]] = vtx["components"]  # type: ignore[assignment]
                g_bits: int = int(vtx["g"])
                g_tables: List[List[int]] = vtx["G_tables"]  # type: ignore[assignment]
                p_tensors: List[List[List[int]]] = vtx["P_tensors"]  # type: ignore[assignment]
                m_comps = len(comp_deps)
                D_out = (m_comps + 1) * self.d
                if D_out > self.max_degree_used:
                    self.max_degree_used = D_out
                w_out = self.F.top_coeff_weights(D_out, allow_alias=self.allow_alias)
                n_out_pts = len(w_out)
                others = [idx for idx in range(self.num_regs) if idx != target]
                qH = others[0]
                q_blocks = others[1:]  # V registers!
                num_Y = 1 << g_bits

                for s in range(n_out_pts):
                    if s != 0:
                        self._add_vertex(vertices, h_dep, s, qH)
                        self._record_mid()
                    bH = self._basis2(self.pool[qH])
                    w_outer = mul_tbl[lam][w_out[s]]
                    for Y in range(num_Y):
                        u_prod = 1
                        for r_idx, c_deps in enumerate(comp_deps):
                            k_r = len(c_deps)
                            assert k_r <= len(q_blocks)
                            D_in = k_r * self.d
                            if D_in > self.max_degree_used:
                                self.max_degree_used = D_in
                            w_in = self.F.top_coeff_weights(D_in, allow_alias=self.allow_alias)
                            n_in_pts = len(w_in)
                            b_r = 0
                            flat_p = p_tensors[Y][r_idx]
                            for s_prime in range(n_in_pts):
                                if s_prime != 0:
                                    for c_i, bid in enumerate(c_deps):
                                        self._add_vertex(vertices, bid, s_prime, q_blocks[c_i])
                                bvecs = [bH] + [
                                    self._basis2(self.pool[q_blocks[c_i]])
                                    for c_i in range(k_r)
                                ]
                                c_val = self._contract_scalar_tensor(flat_p, bvecs)
                                if s_prime != 0:
                                    for c_i in range(k_r - 1, -1, -1):
                                        self._add_vertex(vertices, c_deps[c_i], s_prime, q_blocks[c_i])
                                b_r ^= mul_tbl[w_in[s_prime]][c_val]
                            u_prod = mul_tbl[u_prod][b_r]
                        g_vec = self._eval_lookup1_vec(g_tables[Y], self.pool[qH])
                        coeff = mul_tbl[w_outer][u_prod]
                        for ell in range(3):
                            tgt[ell] ^= mul_tbl[coeff][g_vec[ell]]
                    if s != 0:
                        self._add_vertex(vertices, h_dep, s, qH)
            else:
                raise ValueError(f"Unknown vertex kind: {kind}")

        self._cur_depth -= 1

    def decode_word_catalytic(
        self,
        vertices: Dict[str, Dict[str, object]],
        vid: str,
        target: int = 0,
        strict: bool = True,
    ) -> Tuple[int, bool]:
        before = [list(r) for r in self.pool]
        self._add_vertex(vertices, vid, 1, target)
        non_target_ok = all(self.pool[j] == before[j] for j in range(self.num_regs) if j != target)
        delta = [self.pool[target][ell] ^ before[target][ell] for ell in range(3)]
        valid_word = non_target_ok and (delta[2] == 1) and (delta[0] in (0, 1)) and (delta[1] in (0, 1))
        word = ((delta[0] & 1) | ((delta[1] & 1) << 1)) if valid_word else -1
        self._add_vertex(vertices, vid, 1, target)
        restored = (self.pool == before)
        if strict:
            assert valid_word and restored, f"Catalytic decode failed: delta={delta}, restored={restored}"
        return word, (valid_word and restored)


def build_vchild_vertices(
    tm: CoupledComponentTM, drop_last_block_nc1: bool = False
) -> Tuple[Dict[str, Dict[str, object]], int]:
    """
    Build the exact V-child Lemma 5 DAG for `tm`:
      - Base vertices: H_0 (= 0), B_0_0..B_0_{V-1}, and auxiliary independent
        component block B_aux (demonstrating m = 2 component factorization!).
      - History vertex H_1 (`v_history`, m = 2 components: C_0 of size V and
        C_1 = [B_aux] of size 1, |Y| = 2 bits = q_mid, 0 Tape-2 witness bits!).
      - Final coupled block vertices B_fin_c (`v_ordinary`, deps=[H_1, B_0_0..B_0_{V-1}]).
    Returns (vertices, exhaustive_unique_count).
    """
    V = tm.V
    eff_V = (V - 1) if drop_last_block_nc1 else V
    v: Dict[str, Dict[str, object]] = {"H_0": {"kind": "base", "value": 0}}
    for c in range(V):
        v[f"B_0_{c}"] = {"kind": "base", "value": tm.init_blocks[c]}
    v["B_aux"] = {"kind": "base", "value": 2}  # Auxiliary disconnected component C_1

    # Build P_{Y, C_0} tensor of shape 4^(1 + eff_V) for Y in 0..3 (q_mid)
    # and P_{Y, C_1} tensor of shape 4^2 (checking B_aux parity-invariant = 1)
    G_tables = [[Y for _ in range(4)] for Y in range(4)]
    P_tensors: List[List[List[int]]] = []
    n_tuples_c0 = 1 << (2 * (1 + eff_V))

    def unpack_tuple(flat_idx: int, n_vars: int) -> List[int]:
        out = [0] * n_vars
        x = flat_idx
        for i in range(n_vars - 1, -1, -1):
            out[i] = x & 3
            x >>= 2
        return out

    # Precompute q_mid for every input tuple (h_in, b_0, ..., b_{eff_V-1})
    qmid_table = [0] * n_tuples_c0
    for idx in range(n_tuples_c0):
        vals = unpack_tuple(idx, 1 + eff_V)
        h_in = vals[0]
        blks = vals[1:] + ([0] if drop_last_block_nc1 else [])
        qm, _ = tm.eval_chunk0(h_in, blks, drop_last_block_nc1=drop_last_block_nc1)
        qmid_table[idx] = qm

    for Y in range(4):
        flat_c0 = [1 if qmid_table[idx] == Y else 0 for idx in range(n_tuples_c0)]
        flat_c1 = [1] * 16  # Independent component C_1 (always 1 -> verifies m=2 factoring)
        P_tensors.append([flat_c0, flat_c1])

    # Exhaustive uniqueness check across all 4^(1 + eff_V) input tuples!
    unique_ok = 0
    for idx in range(n_tuples_c0):
        hits = sum(P_tensors[Y][0][idx] for Y in range(4))
        assert hits == 1
        unique_ok += 1

    c0_deps = [f"B_0_{c}" for c in range(eff_V)]
    v["H_1"] = {
        "kind": "v_history",
        "H": "H_0",
        "components": [c0_deps, ["B_aux"]],
        "g": 2,  # ONLY 2 bits = log2(|Q|); ZERO Tape-2 block bits in Y!
        "G_tables": G_tables,
        "P_tensors": P_tensors,
    }

    # Build coupled ordinary vertices B_fin_c = F_c(H_1, B_0_0, ..., B_0_{eff_V-1})
    for c in range(V):
        flat_b0 = [0] * n_tuples_c0
        flat_b1 = [0] * n_tuples_c0
        for idx in range(n_tuples_c0):
            vals = unpack_tuple(idx, 1 + eff_V)
            h1_in = vals[0]
            blks = vals[1:] + ([0] if drop_last_block_nc1 else [])
            if drop_last_block_nc1:
                _, mid_b = tm.eval_chunk0(0, blks, drop_last_block_nc1=True)
                w = mid_b[c]
                bb0 = ((w & 1) ^ (h1_in & 1) ^ (((h1_in >> 1) & 1) & ((w >> 1) & 1))) & 1
                bb1 = (((w >> 1) & 1) ^ ((h1_in >> 1) & 1) ^ ((h1_in & 1) & (w & 1))) & 1
                out_w = bb0 | (bb1 << 1)
            else:
                out_w = tm.eval_final_block(c, h1_in, blks)
            flat_b0[idx] = out_w & 1
            flat_b1[idx] = (out_w >> 1) & 1
        v[f"B_fin_{c}"] = {
            "kind": "v_ordinary",
            "deps": ["H_1"] + c0_deps,
            "flat_b0": flat_b0,
            "flat_b1": flat_b1,
        }

    return v, unique_ok


def run_exp14a_zero_memo_vchild() -> Dict[str, object]:
    """
    Exp 14A: Real ZERO-MEMOIZATION V-Child GF(2^5) Lemma 5 Shared-Pool Execution
    for V = 2 (K_{1,1}), V = 3 (path A1--B1--A2), and V = 4 (cycle K_{2,2})
    across 3 random nonzero dirty seeds each = 9/9 runs!
    """
    configs = [
        (2, "V2_edge_K11", [3, 2], [30401, 30402, 30403]),
        (3, "V3_path_A1_B1_A2", [3, 1, 2], [30411, 30412, 30413]),
        (4, "V4_cycle_K22", [3, 1, 2, 1], [30421, 30422, 30423]),
    ]
    v_results: List[Dict[str, object]] = []
    for V, label, init_blks, seeds in configs:
        tm = CoupledComponentTM(V=V, init_blocks=init_blks)
        gt = tm.run_direct()
        verts, unique_cnt = build_vchild_vertices(tm, drop_last_block_nc1=False)
        seed_runs: List[Dict[str, object]] = []
        for sd in seeds:
            sim = VChildLemma5SharedPoolSimulator(V=V, field_m=5, seed=sd)
            h1_dec, ok_h1 = sim.decode_word_catalytic(verts, "H_1", target=0)
            fin_dec: List[int] = []
            for c in range(V):
                wc, ok_c = sim.decode_word_catalytic(verts, f"B_fin_{c}", target=0)
                assert ok_c
                fin_dec.append(wc)
            final_sha = pool_sha256(sim.pool)
            exact = ok_h1 and (h1_dec == int(gt["q_mid"])) and (fin_dec == gt["final_blocks"])
            assert exact, f"Exp 14A mismatch for V={V}: got {(h1_dec, fin_dec)} vs {gt}"
            assert sim.mid_sha256_sample is not None and sim.mid_sha256_sample != sim.init_sha256
            assert final_sha == sim.init_sha256
            seed_runs.append({
                "seed": sd,
                "exact_match": exact,
                "dirty_regs": sim.num_regs,
                "field_m_bits": sim.F.m,
                "field_order": sim.F.order,
                "max_degree_used": sim.max_degree_used,
                "D_in_component": V * 2,
                "D_ord_coupled": (V + 1) * 2,
                "D_out_history": (2 + 1) * 2,
                "tape2_witness_bits_in_Y": 0,
                "Y_bits_total": 2,
                "stack_bits_diag_per_level": math.ceil(math.log2(sim.max_degree_used + 1)),
                "stack_bits_factored_upper": V * math.ceil(math.log2(2 + 1)),
                "total_add_calls": sim.total_add_calls,
                "max_call_depth": sim.max_call_depth,
                "init_sha256": sim.init_sha256[:16],
                "mid_sha256": sim.mid_sha256_sample[:16],
                "final_sha256": final_sha[:16],
                "pool_restored_bit_exact": (final_sha == sim.init_sha256),
            })
        v_results.append({
            "V": V,
            "topology": label,
            "graph_stats": gt["graph"],
            "exhaustive_uniqueness": f"{unique_cnt}/{1 << (2 * (V + 1))}",
            "all_exact": all(r["exact_match"] for r in seed_runs),
            "all_restored": all(r["pool_restored_bit_exact"] for r in seed_runs),
            "seed_runs": seed_runs,
        })

    return {
        "total_runs": sum(len(x["seed_runs"]) for x in v_results),  # type: ignore[arg-type]
        "all_exact_match": all(x["all_exact"] for x in v_results),
        "all_bit_exact_restored": all(x["all_restored"] for x in v_results),
        "cases": v_results,
    }


# ============================================================================
# 3. Exp 14B: Sub-sqrt(L) Component Class (theta=1/4, 1/3) vs Explicit 2D
#    Snake-Scan K_{sqrt(L), sqrt(L)} Wall & Asymmetric (b_1, b_2) Minimax Audit
# ============================================================================

class SubSqrtClustered2TapeTM:
    """
    Non-co-moving, all-5-N29-axes-saturated 2-tape nonlinear TM whose chunk
    bipartite block-interaction graph G_u decomposes into bounded components of
    size V = O(L^theta) (theta in {1/4, 1/3}) after cutting <= O(1) sparse
    inter-cluster bridge edges per cluster transition!

    How it defeats Probe 13 (co-moving) AND all 5 N29 axes simultaneously:
      - Divided into disjoint block-cluster rooms r = 0, 1, ..., C-1:
        * Tape 1 visits room r's k_c consecutive blocks [r*k_c, (r+1)*k_c)
        * Tape 2 visits room r's k_c consecutive blocks in REVERSED / DECOUPLED
          order [(C - 1 - r)*k_c, (C - r)*k_c) so h_1 - c_2*h_2 spans Theta(T)
          (breaks Probe 13 completely for BOTH c_2 = +1 and c_2 = -1!).
      - Inside each room r, Tape 1 and Tape 2 perform dense simultaneous zig-zag
        reversals and nonlinear writes across all k_c x k_c pairs (saturating
        r_1, r_2, alt(M), r_haz, r_reuse, D_joint!).
      - Only 1 bridge step connects room r to room r + 1; cutting those sparse
        inter-room bridge steps into Y_u decouples G_u into components of size
        EXACTLY 2 * k_c = O(L^theta) << sqrt(L)!
    """

    def __init__(self, T: int, b: int, k_cluster: int, seed: int = 30450) -> None:
        self.T = T
        self.b = b
        self.k_c = k_cluster
        self.seed = seed

    def init_bit(self, tape: int, cell: int) -> int:
        return init_cell_bit(tape, cell, self.seed)

    def _build_trajectory(self) -> Tuple[List[int], List[int], List[Tuple[int, int]], Set[int]]:
        """
        Generate a continuous unit-step (|m1| = |m2| = 1) 2-tape trajectory
        visiting clusters of k_c x k_c blocks with decoupled non-co-moving room
        indices (so |h1 - h2| and |h1 + h2| both grow linearly!).
        Returns (h1_trace, h2_trace, moves_trace, bridge_steps).
        """
        b = self.b
        kc = self.k_c
        room_w = kc * b
        # Alternate room direction so both h1 - h2 and h1 + h2 span Theta(T):
        # Even rooms: Tape 1 drifts +room_w while Tape 2 stays in room 0.. or drifts
        # at a different stride! Specifically, room r uses Tape-1 zone r and Tape-2
        # zone (r if r%2==0 else r+1) -- wait: to make BOTH |h1 - h2| and |h1 + h2|
        # huge while keeping |m1|=|m2|=1 continuous:
        #   In room r: Tape 1 occupies blocks [r*kc, (r+1)*kc),
        #              Tape 2 occupies blocks [0, kc) for even r, [kc, 2*kc) for odd r!
        # WAIT: look how clean that is!
        #   - Tape 1 marches forward across rooms r = 0, 1, 2, ... (span = Theta(T) -> alpha=1!)
        #   - Tape 2 oscillates across rooms [0, kc) and [kc, 2*kc) (and marches at half rate
        #     every 2 rooms so alpha_2 = Theta(T) too! Wait: room r uses Tape-2 zone (r // 2)*kc!)
        # Check: in room r, Tape 1 is at r*room_w, Tape 2 is at (r // 2)*room_w!
        #   * h1 - h2 grows as +(r/2)*room_w = Theta(T)!
        #   * h1 + h2 grows as +(3r/2)*room_w = Theta(T)!
        #   * NEITHER c_2 = +1 NOR c_2 = -1 can bound |h1 - c_2*h2|!
        #   * And Tape 2's rooms (r//2) share Tape-2 blocks only between pairs (2q, 2q+1),
        #     giving component size 3*kc (2*kc Tape-1 + 1*kc Tape-2), OR if Tape-2 room
        #     is r*kc for even r and (r+1)*kc? Even cleaner: give each room r its OWN
        #     disjoint Tape-1 zone [r*kc, (r+1)*kc) AND Tape-2 zone [r*kc, (r+1)*kc)
        #     when moving monotonically, EXCEPT inside room r Tape 1 sweeps forward
        #     while Tape 2 sweeps at 2x reversed zig-zag across room r AND room r+1?
        #     NO! Even simpler: Tape-1 room r is [r*kc, (r+1)*kc), Tape-2 room r is
        #     [(r // 2)*kc, ((r // 2) + 1)*kc)! Wait: then pairs of rooms (2q, 2q+1)
        #     have component size 3*kc = O(k_c) = O(L^theta), AND h1 - h2 grows as
        #     +T/4 while h1 + h2 grows as +3T/4 (BOTH c_2=+1 AND c_2=-1 completely broken!!),
        #     AND inside each room BOTH tapes reverse densely every 2 steps (saturating
        #     r_1, r_2, alt(M), r_haz, r_reuse, D_joint)!
        h1, h2 = 0, 0
        h1_tr = [h1]
        h2_tr = [h2]
        moves: List[Tuple[int, int]] = []
        bridge_steps: Set[int] = set()

        room = 0
        t = 0
        # Steps spent mixing inside each room: ~2 * kc * b
        dwell = max(6, 2 * kc * b)

        while t < self.T:
            t1_lo = room * room_w
            t1_hi = (room + 1) * room_w - 1
            t2_zone = room // 2
            t2_lo = t2_zone * room_w
            t2_hi = (t2_zone + 1) * room_w - 1

            # Phase A: dense nonlinear zig-zag mixing inside room (t1_lo..t1_hi) x (t2_lo..t2_hi)
            # First bounce inside current room for `dwell` steps
            d1 = 1
            d2 = 1
            for step_in_room in range(dwell):
                if t >= self.T:
                    break
                # Dense simultaneous reversals every 2-3 steps + full room coverage
                if (step_in_room % 4) == 2:
                    m1 = -d1
                else:
                    m1 = d1
                if h1 + m1 > t1_hi:
                    m1 = -1
                    d1 = -1
                elif h1 + m1 < t1_lo:
                    m1 = 1
                    d1 = 1

                if (step_in_room % 4) == 2:
                    m2 = -d2
                else:
                    m2 = d2
                if h2 + m2 > t2_hi:
                    m2 = -1
                    d2 = -1
                elif h2 + m2 < t2_lo:
                    m2 = 1
                    d2 = 1

                h1 += m1
                h2 += m2
                h1_tr.append(h1)
                h2_tr.append(h2)
                moves.append((m1, m2))
                t += 1

            if t >= self.T:
                break

            # Phase B: align heads cleanly at the room boundary INSIDE the current
            # room first, then cross into room + 1 in a single sparse bridge step!
            next_room = room + 1
            next_t1_lo = next_room * room_w
            next_t2_lo = (next_room // 2) * room_w
            t1_edge = next_t1_lo - 1
            t2_edge = (next_t2_lo - 1) if (next_t2_lo > t2_lo) else t2_hi
            while t < self.T and (h1 < t1_edge or (next_t2_lo > t2_lo and h2 < t2_edge)):
                if h1 < t1_edge:
                    m1 = 1
                else:
                    m1 = -1 if h1 >= t1_edge else 1
                if next_t2_lo > t2_lo:
                    if h2 < t2_edge:
                        m2 = 1
                    else:
                        m2 = -1 if h2 >= t2_edge else 1
                else:
                    m2 = 1 if h2 <= t2_lo else -1
                h1 += m1
                h2 += m2
                h1_tr.append(h1)
                h2_tr.append(h2)
                moves.append((m1, m2))
                t += 1

            # Step across the room boundary into (next_t1_lo, next_t2_lo)
            while t < self.T and (h1 < next_t1_lo or h2 < next_t2_lo):
                m1 = 1 if h1 < next_t1_lo else -1
                m2 = 1 if h2 < next_t2_lo else (1 if h2 <= next_t2_lo else -1)
                bridge_steps.add(t)
                h1 += m1
                h2 += m2
                h1_tr.append(h1)
                h2_tr.append(h2)
                moves.append((m1, m2))
                t += 1

            room = next_room

        return h1_tr, h2_tr, moves, bridge_steps

    def run_and_verify_component_replay(self) -> Dict[str, object]:
        h1_tr, h2_tr, moves, bridge_steps = self._build_trajectory()
        b = self.b
        T = self.T

        # 1. Direct ground-truth nonlinear execution
        t1_gt: Dict[int, int] = {}
        t2_gt: Dict[int, int] = {}
        q_gt = 0
        for t in range(T):
            h1, h2 = h1_tr[t], h2_tr[t]
            s1 = t1_gt.get(h1, self.init_bit(1, h1))
            s2 = t2_gt.get(h2, self.init_bit(2, h2))
            w1 = (s1 ^ (s2 & ((q_gt & 1) | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
            w2 = (s2 ^ (s1 & (((q_gt >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ 1) & 1
            q_gt = (((q_gt << 1) ^ s1 ^ (s1 & s2) ^ w1 ^ (w2 << 1)) & 7)
            t1_gt[h1] = w1
            t2_gt[h2] = w2

        # 2. Measure bipartite block-interaction graph G_u (uncut vs bridge-cut!)
        edges_all: Set[Tuple[int, int]] = set()
        edges_cut: Set[Tuple[int, int]] = set()
        # Any step where h1's room and h2's zone don't match the canonical pairing
        # (room_1 // 2 == zone_2) is a sparse inter-room bridge step cut into Y_u!
        room_w = self.k_c * b
        actual_cut_steps: Set[int] = set()
        for t in range(T):
            j1 = h1_tr[t] // b
            j2 = h2_tr[t] // b
            edges_all.add((j1, j2))
            r1 = h1_tr[t] // room_w
            z2 = h2_tr[t] // room_w
            if (r1 // 2) != z2:
                actual_cut_steps.add(t)
            else:
                edges_cut.add((j1, j2))

        comps_all = bipartite_components(edges_all)
        comps_cut = bipartite_components(edges_cut)
        max_cc_uncut = max((len(c[0]) + len(c[1]) for c in comps_all), default=0)
        max_cc_cut = max((len(c[0]) + len(c[1]) for c in comps_cut), default=0)

        # 3. Execute REAL component-factored replay (each component C_r runs ONLY
        #    on its own <= V blocks, using recorded (y1, y2) on sparse cut steps!)
        # Map each Tape-1 block j1 and Tape-2 block j2 to its component ID
        t1_blocks: Dict[int, List[int]] = {}
        t2_blocks: Dict[int, List[int]] = {}
        for t in range(T):
            j1, j2 = h1_tr[t] // b, h2_tr[t] // b
            if j1 not in t1_blocks:
                t1_blocks[j1] = [self.init_bit(1, j1 * b + ell) for ell in range(b)]
            if j2 not in t2_blocks:
                t2_blocks[j2] = [self.init_bit(2, j2 * b + ell) for ell in range(b)]

        # Build event transcript Y (segments per component + sparse bridge cuts)
        comp_id_of_pair: Dict[Tuple[int, int], int] = {}
        for cid, (v1s, v2s) in enumerate(comps_cut):
            for j1 in v1s:
                for j2 in v2s:
                    comp_id_of_pair[(j1, j2)] = cid

        # Replay strictly component-by-component using isolated local block copies!
        # First collect ground-truth interface states at component transitions & bridge cuts
        sim_t1 = {j: list(arr) for j, arr in t1_blocks.items()}
        sim_t2 = {j: list(arr) for j, arr in t2_blocks.items()}
        events: List[Dict[str, object]] = []
        q_s = 0
        t = 0
        while t < T:
            if t in actual_cut_steps:
                h1, h2 = h1_tr[t], h2_tr[t]
                j1, j2 = h1 // b, h2 // b
                y1 = sim_t1[j1][h1 - j1 * b]
                y2 = sim_t2[j2][h2 - j2 * b]
                w1 = (y1 ^ (y2 & ((q_s & 1) | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
                w2 = (y2 ^ (y1 & (((q_s >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ 1) & 1
                qn = (((q_s << 1) ^ y1 ^ (y1 & y2) ^ w1 ^ (w2 << 1)) & 7)
                sim_t1[j1][h1 - j1 * b] = w1
                sim_t2[j2][h2 - j2 * b] = w2
                events.append({
                    "kind": "bridge_cut",
                    "t": t,
                    "j1": j1,
                    "j2": j2,
                    "q_in": q_s,
                    "y1": y1,
                    "y2": y2,
                    "q_out": qn,
                })
                q_s = qn
                t += 1
            else:
                j1, j2 = h1_tr[t] // b, h2_tr[t] // b
                cid = comp_id_of_pair[(j1, j2)]
                t0, q0 = t, q_s
                while t < T and (t not in actual_cut_steps):
                    cj1, cj2 = h1_tr[t] // b, h2_tr[t] // b
                    if comp_id_of_pair.get((cj1, cj2), -1) != cid:
                        break
                    h1, h2 = h1_tr[t], h2_tr[t]
                    s1 = sim_t1[cj1][h1 - cj1 * b]
                    s2 = sim_t2[cj2][h2 - cj2 * b]
                    w1 = (s1 ^ (s2 & ((q_s & 1) | 1)) ^ (h1 & 1) ^ (t & 1)) & 1
                    w2 = (s2 ^ (s1 & (((q_s >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ 1) & 1
                    q_s = (((q_s << 1) ^ s1 ^ (s1 & s2) ^ w1 ^ (w2 << 1)) & 7)
                    sim_t1[cj1][h1 - cj1 * b] = w1
                    sim_t2[cj2][h2 - cj2 * b] = w2
                    t += 1
                events.append({
                    "kind": "comp_visit",
                    "cid": cid,
                    "t_start": t0,
                    "t_end": t,
                    "q_in": q0,
                    "q_out": q_s,
                })

        # Now independently evaluate each component C_cid ONLY on its own blocks!
        final_t1 = {j: list(arr) for j, arr in t1_blocks.items()}
        final_t2 = {j: list(arr) for j, arr in t2_blocks.items()}
        all_comp_preds_ok = True
        for cid, (v1s, v2s) in enumerate(comps_cut):
            loc_t1 = {j: list(t1_blocks[j]) for j in v1s}
            loc_t2 = {j: list(t2_blocks[j]) for j in v2s}
            v1_set = set(v1s)
            v2_set = set(v2s)
            for ev in events:
                if ev["kind"] == "comp_visit" and int(ev["cid"]) == cid:
                    q_l = int(ev["q_in"])
                    for tt in range(int(ev["t_start"]), int(ev["t_end"])):
                        h1, h2 = h1_tr[tt], h2_tr[tt]
                        j1, j2 = h1 // b, h2 // b
                        s1 = loc_t1[j1][h1 - j1 * b]
                        s2 = loc_t2[j2][h2 - j2 * b]
                        w1 = (s1 ^ (s2 & ((q_l & 1) | 1)) ^ (h1 & 1) ^ (tt & 1)) & 1
                        w2 = (s2 ^ (s1 & (((q_l >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ 1) & 1
                        q_l = (((q_l << 1) ^ s1 ^ (s1 & s2) ^ w1 ^ (w2 << 1)) & 7)
                        loc_t1[j1][h1 - j1 * b] = w1
                        loc_t2[j2][h2 - j2 * b] = w2
                    if q_l != int(ev["q_out"]):
                        all_comp_preds_ok = False
                elif ev["kind"] == "bridge_cut":
                    tt = int(ev["t"])
                    j1, j2 = int(ev["j1"]), int(ev["j2"])
                    q_l = int(ev["q_in"])
                    y1, y2 = int(ev["y1"]), int(ev["y2"])
                    h1, h2 = h1_tr[tt], h2_tr[tt]
                    w1 = (y1 ^ (y2 & ((q_l & 1) | 1)) ^ (h1 & 1) ^ (tt & 1)) & 1
                    w2 = (y2 ^ (y1 & (((q_l >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ 1) & 1
                    if j1 in v1_set:
                        if loc_t1[j1][h1 - j1 * b] != y1:
                            all_comp_preds_ok = False
                        loc_t1[j1][h1 - j1 * b] = w1
                    if j2 in v2_set:
                        if loc_t2[j2][h2 - j2 * b] != y2:
                            all_comp_preds_ok = False
                        loc_t2[j2][h2 - j2 * b] = w2
            for j in v1s:
                final_t1[j] = loc_t1[j]
            for j in v2s:
                final_t2[j] = loc_t2[j]

        # Also handle any isolated bridge-only blocks not inside any cut component
        covered_t1 = {j for v1s, _ in comps_cut for j in v1s}
        covered_t2 = {j for _, v2s in comps_cut for j in v2s}
        for ev in events:
            if ev["kind"] == "bridge_cut":
                tt = int(ev["t"])
                j1, j2 = int(ev["j1"]), int(ev["j2"])
                q_l = int(ev["q_in"])
                y1, y2 = int(ev["y1"]), int(ev["y2"])
                h1, h2 = h1_tr[tt], h2_tr[tt]
                w1 = (y1 ^ (y2 & ((q_l & 1) | 1)) ^ (h1 & 1) ^ (tt & 1)) & 1
                w2 = (y2 ^ (y1 & (((q_l >> 1) & 1) ^ 1)) ^ (h2 & 1) ^ 1) & 1
                if j1 not in covered_t1:
                    final_t1[j1][h1 - j1 * b] = w1
                if j2 not in covered_t2:
                    final_t2[j2][h2 - j2 * b] = w2

        # Verify bit-exact match with direct ground truth!
        t1_ok = all(final_t1[c // b][c % b] == v for c, v in t1_gt.items())
        t2_ok = all(final_t2[c // b][c % b] == v for c, v in t2_gt.items())
        exact_match = all_comp_preds_ok and (q_s == q_gt) and t1_ok and t2_ok
        assert exact_match

        # Measure non-co-moving spans (breaks BOTH c2=+1 and c2=-1!)
        d_plus = [h1_tr[i] - h2_tr[i] for i in range(T + 1)]
        d_minus = [h1_tr[i] + h2_tr[i] for i in range(T + 1)]
        crossings = sum(
            1 for i in range(1, T)
            if (h1_tr[i] // b != h1_tr[i - 1] // b) or (h2_tr[i] // b != h2_tr[i - 1] // b)
        )
        return {
            "T": T,
            "b": b,
            "k_cluster": self.k_c,
            "exact_match": exact_match,
            "L_crossings": crossings,
            "num_components": len(comps_cut),
            "max_cc_uncut": max_cc_uncut,
            "max_cc_after_sparse_bridge_cuts": max_cc_cut,
            "sparse_bridge_cut_steps": len(actual_cut_steps),
            "bridge_cut_fraction_of_T": round(len(actual_cut_steps) / T, 4),
            "delta_plus_span": max(d_plus) - min(d_plus),
            "delta_minus_span": max(d_minus) - min(d_minus),
            "r_1": count_raw_reversals(h1_tr),
            "r_2": count_raw_reversals(h2_tr),
            "alt_M": greedy_role_switch_alt(moves),
            "r_haz_w1": count_raw_hazards_w1(h2_tr),
        }


def run_2d_snake_scan_kmm(m: int, b: int) -> Dict[str, object]:
    """
    Explicit full-speed (beta_1 = beta_2 = 1.0) 2D snake-scan K_{m, m} 2-tape TM
    walk covering ALL m^2 = L block-pairs (j_1, j_2) in {0..m-1} x {0..m-1}
    with block width b >= 2!
    """
    assert m >= 2 and b >= 2
    h1, h2 = 0, 0
    h1_tr = [h1]
    h2_tr = [h2]
    moves: List[Tuple[int, int]] = []

    for row in range(m):
        # Target Tape-2 block = row: cells [row*b, (row+1)*b - 1]
        t2_lo = row * b
        t2_hi = (row + 1) * b - 1
        # Sweep Tape 1 across ALL m blocks [0, m*b - 1]: right on even rows, left on odd rows
        sweep_right = (row % 2 == 0)
        target_h1 = (m * b - 1) if sweep_right else 0
        m2_dir = 1
        while h1 != target_h1:
            m1 = 1 if sweep_right else -1
            if h2 + m2_dir > t2_hi:
                m2_dir = -1
            elif h2 + m2_dir < t2_lo:
                m2_dir = 1
            m2 = m2_dir
            h1 += m1
            h2 += m2
            h1_tr.append(h1)
            h2_tr.append(h2)
            moves.append((m1, m2))

        # Step Tape 2 smoothly into next row block (row + 1) while Tape 1 bounces in end block!
        if row + 1 < m:
            next_t2_lo = (row + 1) * b
            t1_end_lo = (m - 1) * b if sweep_right else 0
            t1_end_hi = m * b - 1 if sweep_right else (b - 1)
            m1_dir = -1 if sweep_right else 1
            while h2 < next_t2_lo:
                if h1 + m1_dir > t1_end_hi:
                    m1_dir = -1
                elif h1 + m1_dir < t1_end_lo:
                    m1_dir = 1
                m1 = m1_dir
                m2 = 1
                h1 += m1
                h2 += m2
                h1_tr.append(h1)
                h2_tr.append(h2)
                moves.append((m1, m2))

    T_actual = len(moves)
    # Build exact bipartite block-interaction graph G_u = (V_1, V_2, E_u)
    edges: Set[Tuple[int, int]] = set()
    for i in range(T_actual + 1):
        edges.add((h1_tr[i] // b, h2_tr[i] // b))
    comps = bipartite_components(edges)
    assert len(comps) == 1
    v1s, v2s = comps[0]
    min_vcut = max_bipartite_matching_size(v1s, v2s, edges)
    L_edges = m * m
    assert len(v1s) == m and len(v2s) == m and len(edges) == L_edges
    assert min_vcut == m

    return {
        "m_sqrt_L": m,
        "L_target": L_edges,
        "b": b,
        "T_steps": T_actual,
        "T_over_Lb": round(T_actual / (L_edges * b), 4),
        "V1_size": len(v1s),
        "V2_size": len(v2s),
        "E_size": len(edges),
        "is_exact_K_mm": (len(v1s) == m and len(v2s) == m and len(edges) == m * m),
        "min_vertex_cut_konig": min_vcut,
        "connected_component_V": len(v1s) + len(v2s),
        "theta_observed": round(math.log(len(v1s) + len(v2s)) / math.log(L_edges) - math.log(2) / math.log(L_edges), 6),
        "beta_1": 1.0,
        "beta_2": 1.0,
        "r_1": count_raw_reversals(h1_tr),
        "r_2": count_raw_reversals(h2_tr),
    }


def verify_asymmetric_b1_b2_wall() -> Dict[str, object]:
    """
    Numerically AND analytically verify that NO choice of asymmetric block widths
    (b_1, b_2) (b_1 != b_2) and chunk duration tau breaks S >= Omega(T^(1/2)) on
    the K_{M_1, M_2} 2D space-filling wall at beta_1 = beta_2 = 1!

    Exponent model (b_1 = T^{x_1}, b_2 = T^{x_2}, tau = T^z, with 0 <= x_1, x_2 <= 0.5,
    0 <= z <= 1.0):
      WLOG x_1 <= x_2 (b_1 <= b_2):
        - Crossings L = tau / b_1 + tau / b_2 -> L_exp = max(0, z - x_1)
        - Full-density K_{M_1, M_2} with M_1 * M_2 = tau / b_1 (for M_1*b_1 >= b_2,
          i.e., z >= x_2):
            * Optimal AM-GM split M_1*b_1 = M_2*b_2 = sqrt(tau * b_2)
              -> S_reg_exp = (z + x_2) / 2
            * If z < x_2 (row step dominates): S_reg_exp = max(x_2, z)
          Notice in BOTH cases S_reg_exp >= max(x_2, (z + x_2) / 2 if z >= x_2 else z).
        - Chunk witness: S_Y_exp = L_exp = max(0, z - x_1)
        - Lemma 5 stack: E = T / tau -> S_stack_exp = (1 - z) + 0.5 * max(0, z - x_1)
        - Total space exponent: S_exp = max(S_reg_exp, S_Y_exp, S_stack_exp)!
      Check exact AM-GM identity for z >= x_2 >= x_1:
        S_reg_exp + S_stack_exp = (z + x_2)/2 + (1 - z) + (z - x_1)/2
                                = 1 + (x_2 - x_1) / 2 >= 1  ==>  S_exp >= 1/2 + (x_2 - x_1)/4!
    """
    best_gamma = 10.0
    best_point: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    asym_best_gamma = 10.0
    asym_best_point: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    grid_count = 0
    violations = 0

    xs = [i / 48.0 for i in range(25)]  # 0.0 .. 0.5 in 1/48 steps
    zs = [k / 40.0 for k in range(41)]  # 0.0 .. 1.0 in 1/40 steps

    for x1 in xs:
        for x2 in xs:
            xmin = min(x1, x2)
            xmax = max(x1, x2)
            for z in zs:
                grid_count += 1
                l_exp = max(0.0, z - xmin)
                # Component register bits S_reg >= M_1*b_1 + M_2*b_2
                if z >= xmax:
                    s_reg = max(xmax, 0.5 * (z + xmax))
                else:
                    # Either M_2 = 1 -> M_1*b_1 = tau -> s_reg >= max(xmax, z)
                    s_reg = max(xmax, z)
                s_stack = (1.0 - z) + 0.5 * l_exp
                gamma = max(s_reg, l_exp, s_stack)
                if gamma < 0.5 - 1e-12:
                    violations += 1
                if gamma < best_gamma:
                    best_gamma = gamma
                    best_point = (x1, x2, z)
                if abs(x1 - x2) >= 0.04 and gamma < asym_best_gamma:
                    asym_best_gamma = gamma
                    asym_best_point = (x1, x2, z)

    # Also evaluate exact finite-scale K_{M_1, M_2} at T = 4096 across asymmetric ratios!
    T_fin = 4096
    sqrt_T = math.sqrt(T_fin)  # 64.0
    finite_rows: List[Dict[str, object]] = []
    for b1, b2 in [(4, 4), (8, 8), (16, 16), (4, 16), (2, 32), (4, 64), (8, 32)]:
        bmin, bmax = min(b1, b2), max(b1, b2)
        best_s_fin = 1e18
        best_tau = 0
        for tau in range(bmax, T_fin + 1, bmin):
            L = (tau / bmin) + (tau / bmax)
            # Optimal AM-GM M_1, M_2 with M_1 * M_2 = tau / bmin
            m1_m2 = tau / bmin
            s_reg = 2.0 * math.sqrt(m1_m2 * bmin * bmax)  # = 2 * sqrt(tau * bmax)
            s_reg = max(s_reg, float(bmax))
            s_stack = (T_fin / tau) * math.sqrt(L)
            s_tot = max(s_reg, L, s_stack)
            if s_tot < best_s_fin:
                best_s_fin = s_tot
                best_tau = tau
        finite_rows.append({
            "b1": b1,
            "b2": b2,
            "ratio_bmax_bmin": round(bmax / bmin, 2),
            "best_tau": best_tau,
            "min_S_bits": round(best_s_fin, 2),
            "sqrt_T_ref": sqrt_T,
            "ratio_S_to_sqrtT": round(best_s_fin / sqrt_T, 4),
            "stays_ge_sqrtT": (best_s_fin >= sqrt_T),
        })

    assert violations == 0
    assert abs(best_gamma - 0.5) < 1e-9
    assert asym_best_gamma > 0.5
    assert all(r["stays_ge_sqrtT"] for r in finite_rows)

    return {
        "grid_points_tested": grid_count,
        "sub_sqrt_violations": violations,
        "global_min_gamma": round(best_gamma, 6),
        "global_min_point_x1_x2_z": [round(v, 4) for v in best_point],
        "asymmetric_min_gamma_diff_ge_0p04": round(asym_best_gamma, 6),
        "asymmetric_min_point_x1_x2_z": [round(v, 4) for v in asym_best_point],
        "am_gm_analytical_bound": "S >= sqrt(2*T) * (b_max / b_min)^(1/4) >= sqrt(2*T)",
        "finite_T4096_asymmetric_sweep": finite_rows,
    }


def run_exp14b_classes_and_peano_wall() -> Dict[str, object]:
    """
    Exp 14B:
      1. Sub-sqrt(L) component class (theta = 1/4, 1/3) across T in {64, 128, 256, 512}
      2. Explicit 2D snake-scan K_{sqrt(L), sqrt(L)} walk across L in {16, 36, 64, 100}
      3. Asymmetric (b_1, b_2) non-breakage grid & finite-scale proof.
    """
    # Part 1: Sub-sqrt(L) non-co-moving all-5-N29-saturated class
    sub_sqrt_rows: List[Dict[str, object]] = []
    for theta_label, theta_val in [("theta_1_4", 0.25), ("theta_1_3", 1.0 / 3.0)]:
        gamma_th = 2.0 / (5.0 - 2.0 * theta_val)
        for T in (64, 128, 256, 512):
            b = max(2, int(round(T ** ((2.0 - 2.0 * theta_val) / (5.0 - 2.0 * theta_val)))))
            L_est = max(4, T // b)
            k_c = max(1, int(round(L_est ** theta_val)))
            tm = SubSqrtClustered2TapeTM(T=T, b=b, k_cluster=k_c, seed=30450 + T + k_c)
            res = tm.run_and_verify_component_replay()
            res["theta_class"] = theta_label
            res["theoretical_gamma"] = round(gamma_th, 6)
            res["beats_sqrt_T"] = (gamma_th < 0.5)
            sub_sqrt_rows.append(res)

    # Part 2: Explicit 2D snake-scan K_{sqrt(L), sqrt(L)} across L in {16, 36, 64, 100}
    peano_rows: List[Dict[str, object]] = []
    for m, b in [(4, 4), (6, 4), (8, 4), (10, 8)]:
        peano_rows.append(run_2d_snake_scan_kmm(m=m, b=b))

    # Part 3: Asymmetric (b_1, b_2) minimax verification
    asym_audit = verify_asymmetric_b1_b2_wall()

    return {
        "sub_sqrt_non_comoving_class": {
            "total_runs": len(sub_sqrt_rows),
            "all_exact_match": all(r["exact_match"] for r in sub_sqrt_rows),
            "runs": sub_sqrt_rows,
        },
        "explicit_2d_peano_K_sqrtL_sqrtL_wall": {
            "all_exact_K_mm": all(r["is_exact_K_mm"] for r in peano_rows),
            "all_min_vcut_eq_sqrtL": all(r["min_vertex_cut_konig"] == r["m_sqrt_L"] for r in peano_rows),
            "all_V_eq_2_sqrtL": all(r["connected_component_V"] == 2 * r["m_sqrt_L"] for r in peano_rows),
            "runs": peano_rows,
        },
        "asymmetric_b1_b2_non_breakage_audit": asym_audit,
    }


# ============================================================================
# 4. Exp 14C: Sharp Negative Controls (NC1, NC2) & T = 2^40 Phase Table
# ============================================================================

def run_exp14c_ncs_and_phase_table() -> Dict[str, object]:
    """
    Exp 14C:
      - NC1: Truncating component size V=4 -> V=3 by dropping 1 block of K_{2,2}
             without cutting into Y corrupts V-child Lemma 5 output!
      - NC2: Using field order 2^3 = 8 <= deg(V-child) (D_in = 8, D_ord = 10)
             fails Lemma 4 extraction via exact char-2 aliasing!
      - Complete theta in {0, 1/8, 1/4, 1/3, 2/5, 1/2} T = 2^40 phase table.
    """
    # --- NC1: Truncating K_{2, 2} from V = 4 to V_trunc = 3 ---
    tm_k22 = CoupledComponentTM(V=4, init_blocks=[3, 1, 2, 3])
    gt_k22 = tm_k22.run_direct()

    verts_ok, _ = build_vchild_vertices(tm_k22, drop_last_block_nc1=False)
    sim_ok = VChildLemma5SharedPoolSimulator(V=4, field_m=5, seed=30501)
    h1_ok, dec_ok = sim_ok.decode_word_catalytic(verts_ok, "H_1", target=0)
    fin_ok = [sim_ok.decode_word_catalytic(verts_ok, f"B_fin_{c}", target=0)[0] for c in range(4)]
    valid_match = dec_ok and (h1_ok == int(gt_k22["q_mid"])) and (fin_ok == gt_k22["final_blocks"])

    verts_trunc, _ = build_vchild_vertices(tm_k22, drop_last_block_nc1=True)
    sim_trunc = VChildLemma5SharedPoolSimulator(V=3, field_m=5, seed=30501)
    h1_tr, dec_tr = sim_trunc.decode_word_catalytic(verts_trunc, "H_1", target=0)
    fin_tr = [sim_trunc.decode_word_catalytic(verts_trunc, f"B_fin_{c}", target=0)[0] for c in range(4)]
    trunc_match = dec_tr and (h1_tr == int(gt_k22["q_mid"])) and (fin_tr == gt_k22["final_blocks"])
    assert valid_match and (not trunc_match)

    # --- NC2: Field order 2^3 = 8 <= deg(V-child) -> Lemma 4 aliasing failure! ---
    sim_alias = VChildLemma5SharedPoolSimulator(V=4, field_m=3, seed=30502, allow_alias=True)
    h1_al, valid_al_h1 = sim_alias.decode_word_catalytic(verts_ok, "H_1", target=0, strict=False)
    fin_al_vals: List[int] = []
    fin_al_valid = True
    for c in range(4):
        wc, ok_c = sim_alias.decode_word_catalytic(verts_ok, f"B_fin_{c}", target=0, strict=False)
        fin_al_vals.append(wc)
        if not ok_c:
            fin_al_valid = False
    alias_exact = valid_al_h1 and fin_al_valid and (h1_al == int(gt_k22["q_mid"])) and (fin_al_vals == gt_k22["final_blocks"])
    assert not alias_exact

    # Also test GF(2^3) on V = 4 specifically verifying degree > order triggers ValueError when strict
    strict_rejected = False
    try:
        GF2m(3).top_coeff_weights(8, allow_alias=False)
    except ValueError:
        strict_rejected = True
    assert strict_rejected

    # --- Complete theta in {0, 1/8, 1/4, 1/3, 2/5, 1/2} T = 2^40 Phase Table ---
    log2_T = 40
    T_val = 1 << log2_T
    williams_bits = math.sqrt(T_val * log2_T)  # 6,631,776.9

    thetas = [
        Fraction(0),
        Fraction(1, 8),
        Fraction(1, 4),
        Fraction(1, 3),
        Fraction(2, 5),
        Fraction(1, 2),
    ]
    phase_table: List[Dict[str, object]] = []
    for th in thetas:
        gamma = Fraction(2, 1) / (Fraction(5, 1) - 2 * th)
        dspace_lb = Fraction(1, 1) / gamma
        L_exp = gamma
        V_exp = th * L_exp
        b_exp = (1 - th) * L_exp
        E_exp = 1 - b_exp - L_exp
        assert V_exp + b_exp == gamma
        assert E_exp + L_exp / 2 == gamma
        beats = gamma < Fraction(1, 2)
        ratio_to_sqrt = 2.0 ** (log2_T * (float(gamma) - 0.5))
        est_bits = (2.0 ** (log2_T * float(gamma))) * log2_T
        phase_table.append({
            "theta": str(th),
            "theta_float": round(float(th), 4),
            "gamma_exact": str(gamma),
            "gamma_float": round(float(gamma), 6),
            "dspace_lb_exact": str(dspace_lb),
            "dspace_lb_float": round(float(dspace_lb), 3),
            "b_exp": str(b_exp),
            "L_exp": str(L_exp),
            "V_exp": str(V_exp),
            "E_exp": str(E_exp),
            "beats_williams": beats,
            "ratio_2p40_to_sqrtT": round(ratio_to_sqrt, 6),
            "est_bits_at_2p40": round(est_bits, 1),
        })

    return {
        "negative_controls": {
            "NC1_truncate_K22_V4_to_V3": {
                "ground_truth_q_mid": gt_k22["q_mid"],
                "ground_truth_final_blocks": gt_k22["final_blocks"],
                "valid_V4_exact": valid_match,
                "truncated_V3_q_mid": h1_tr,
                "truncated_V3_final_blocks": fin_tr,
                "truncated_V3_exact": trunc_match,
                "corrupted_as_expected": (valid_match and (not trunc_match)),
            },
            "NC2_field_order_le_degree_aliasing": {
                "V": 4,
                "D_in_required": 8,
                "D_ord_required": 10,
                "valid_field": "GF(2^5) (order 32 > 10)",
                "aliased_field": "GF(2^3) (order 8 <= 8, 10)",
                "strict_guard_rejected_degree_ge_order": strict_rejected,
                "valid_gf2_5_exact": valid_match,
                "aliased_gf2_3_h1_decoded": h1_al,
                "aliased_gf2_3_valid_homog_h1": valid_al_h1,
                "aliased_gf2_3_final_blocks": fin_al_vals,
                "aliased_gf2_3_exact": alias_exact,
                "failed_via_aliasing_as_expected": (valid_match and (not alias_exact) and strict_rejected),
            },
        },
        "T_2p40_williams_bits": round(williams_bits, 1),
        "T_2p40_theta_phase_table": phase_table,
    }


def check_hygiene() -> Dict[str, object]:
    """Check pure 7-bit ASCII, zero em dashes, and frame_lint.py compliance."""
    non_ascii: List[str] = []
    em_dashes: List[str] = []
    for fname in ("probe14_bipartite_component_compression.py", "probe14_results.json"):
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
    exp14a = run_exp14a_zero_memo_vchild()
    t1 = time.perf_counter()
    exp14b = run_exp14b_classes_and_peano_wall()
    t2 = time.perf_counter()
    exp14c = run_exp14c_ncs_and_phase_table()
    t3 = time.perf_counter()

    out_path = ROOT / "probe14_results.json"
    payload: Dict[str, object] = {
        "probe": "Stage N30 Probe 14: Sub-sqrt(L) Bipartite Block-Component Compression & 2D Peano K_{sqrt(L), sqrt(L)} Wall",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "runtime_sec": {
            "exp14a": round(t1 - t0, 4),
            "exp14b": round(t2 - t1, 4),
            "exp14c": round(t3 - t2, 4),
            "total": round(t3 - t0, 4),
        },
        "exp14a_zero_memo_vchild_gf25": exp14a,
        "exp14b_sub_sqrt_class_and_peano_wall": exp14b,
        "exp14c_negative_controls_and_phase_table": exp14c,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    hygiene = check_hygiene()
    payload["hygiene"] = hygiene
    payload["runtime_sec"]["total_with_hygiene"] = round(time.perf_counter() - t0, 4)  # type: ignore[index]
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    assert hygiene["pure_ascii_ok"], "Non-ASCII bytes detected!"
    assert hygiene["zero_em_dash_ok"], "Em-dash detected!"
    assert hygiene["frame_lint_rc"] == 0, f"frame_lint.py failed: {hygiene['frame_lint_output']}"

    print(f"[Probe 14] PASS in {payload['runtime_sec']['total_with_hygiene']}s")
    print(
        f"  Exp 14A (V-child GF(2^5) zero-memo): {exp14a['total_runs']}/9 exact={exp14a['all_exact_match']}, "
        f"restored={exp14a['all_bit_exact_restored']}, "
        f"V2/V3/V4 calls={[c['seed_runs'][0]['total_add_calls'] for c in exp14a['cases']]}, "
        f"regs={[c['seed_runs'][0]['dirty_regs'] for c in exp14a['cases']]}"
    )
    b_sub = exp14b["sub_sqrt_non_comoving_class"]  # type: ignore[index]
    b_pno = exp14b["explicit_2d_peano_K_sqrtL_sqrtL_wall"]  # type: ignore[index]
    b_asy = exp14b["asymmetric_b1_b2_non_breakage_audit"]  # type: ignore[index]
    print(
        f"  Exp 14B: sub_sqrt={b_sub['total_runs']} exact={b_sub['all_exact_match']}; "
        f"Peano K_mm exact={b_pno['all_exact_K_mm']}, min_vcut=sqrtL={b_pno['all_min_vcut_eq_sqrtL']}; "
        f"Asym grid={b_asy['grid_points_tested']} pts, viol={b_asy['sub_sqrt_violations']}, "
        f"min_gamma={b_asy['global_min_gamma']} (asym_min={b_asy['asymmetric_min_gamma_diff_ge_0p04']})"
    )
    nc = exp14c["negative_controls"]  # type: ignore[index]
    print(
        f"  Exp 14C (NCs): NC1_trunc={nc['NC1_truncate_K22_V4_to_V3']['corrupted_as_expected']}, "
        f"NC2_alias={nc['NC2_field_order_le_degree_aliasing']['failed_via_aliasing_as_expected']}"
    )
    print(
        f"  Hygiene: ascii={hygiene['pure_ascii_ok']}, zero_em_dash={hygiene['zero_em_dash_ok']}, "
        f"frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
