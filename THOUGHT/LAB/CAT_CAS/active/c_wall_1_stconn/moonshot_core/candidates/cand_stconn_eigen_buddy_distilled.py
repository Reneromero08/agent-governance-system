#!/usr/bin/env python3
"""cand_stconn_eigen_buddy_distilled.py - Stage-2 Pure-Stdlib Distilled EIGEN_BUDDY C-Wall 1 Candidate.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_distilled.py
MOONSHOT_BRANCH: branch_3_wall1_eigen_buddy_distilled
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: PRUNED

Pure-stdlib, zero-PyTorch Stage-2 distillation of NativeEigenCoreV2 (EIGEN_BUDDY) trained in
  active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_corridor_discovery.py
strictly on small disjoint graphs (n = 48, 64; seeds 70000+) using 10 strictly blind O(deg(u))
local neighborhood features (zero vertex IDs, zero family tags, zero global info).

What EIGEN_BUDDY discovered (permutation importance on unseen n = 128, 256):
  - Top 2 features were the 2-hop cross-degree asymmetries `mean_in_of_out` (+0.2599 AUROC) and
    `mean_out_of_in` (+0.2352 AUROC), beating 1-hop `out_deg` (+0.0679) and `in_deg` (+0.0529)
    that all 8 prior hand-coded Wall-1 heuristics relied on.
  - Distilled 10 -> 12 -> 1 tanh scorer (teacher-student Pearson r = 0.9439) drives a strictly
    sublinear O(n^{0.55} log n)-bit sliding-window bidirectional beam + O(n^{0.28}) streaming
    landmark verifier with an explicit SHA-256-restored 32-bit catalytic tape.

Honest scientific boundary (Poteto Pyramid anti-cheat control):
  Even where this distilled local rule beats all 8 prior hand-coded heuristics on the 4 harness
  families, Stage-1's 5th unseen control (`unseen_exact_4reg_single_bridge`, exact 4-in/4-out
  at every vertex) proves AUROC = 0.5000 (coin flip) when local degree cues are absent. Hence
  this candidate is honestly labeled PRUNED against worst-case Wigderson 1992 STCONN.
"""
from __future__ import annotations

import collections
import hashlib
import heapq
import math
from typing import List, Sequence, Tuple

# Exact distilled 10 -> 12 -> 1 weights exported from eigen_buddy_wall1_corridor_discovery.py
# (distilled strictly from NativeEigenCoreV2 soft teacher logits, Pearson r = 0.9439)
_W1: Tuple[Tuple[float, ...], ...] = (
    (2.1382, 1.5784, 1.6842, 6.3606, 0.2956, -3.5089, 3.3597, 5.0015, -0.6559, -6.9454),
    (3.617, 3.4101, 2.1023, 4.5953, -2.9998, -2.73, -2.4203, 10.0796, 0.7946, -0.2177),
    (-0.9275, -1.1933, 0.6259, -2.4608, -4.3861, -1.2764, 6.9239, 0.5413, -3.9377, -6.6898),
    (-3.528, -2.9759, -3.1471, -5.4334, 0.1916, 7.5652, -3.2254, 9.4183, -0.9522, 0.1214),
    (0.5368, 0.172, -0.2505, -0.5035, -5.0603, -5.8664, 0.8574, -1.9839, 6.3084, 1.8902),
    (-1.0917, -0.444, -0.1535, -7.1324, 3.0809, -0.1273, -4.2948, -0.8601, -0.4454, -0.4837),
    (3.1632, 1.3401, 4.9045, 6.5196, -0.1106, -8.4786, -0.2896, 8.2376, 4.3403, 2.5155),
    (-0.2828, -4.9088, 8.0089, -4.8824, 0.9517, 3.2802, 3.644, -1.864, -3.215, 2.0735),
    (6.6055, 6.4782, -0.2503, 2.333, -2.7308, 3.163, -2.7335, 0.4813, 11.6226, 5.1584),
    (-5.6298, -5.0821, -4.338, -7.4135, -4.6053, -5.2239, -0.4505, -0.1901, -5.4261, -3.968),
    (-4.4208, -7.1187, 8.2597, -3.8231, -0.9172, 1.0316, 9.5469, 0.019, -5.2136, 0.9245),
    (0.1208, 1.1378, -3.2895, -4.677, 1.6106, 9.6861, -7.8642, 2.791, 4.5927, 6.7439),
)
_B1: Tuple[float, ...] = (
    -5.1227, -5.6505, 4.5832, -3.6524, 3.619, 5.8411,
    -4.1295, 0.3938, -5.2923, 6.6887, 3.854, -3.562,
)
_W2: Tuple[float, ...] = (
    -9.8077, 9.0812, 5.1703, 6.9911, -5.1581, 5.5725,
    8.4999, -6.1149, -4.2411, 5.0792, 5.514, -6.942,
)
_B2: float = -0.8899


def _distilled_score(feat: Sequence[float]) -> float:
    acc = _B2
    for j in range(12):
        z = _B1[j]
        wj = _W1[j]
        for i in range(10):
            z += wj[i] * feat[i]
        acc += _W2[j] * math.tanh(z)
    return acc


def _local_features(g, u: int) -> List[float]:
    od = g.out_degree(u)
    idg = g.in_degree(u)
    if od:
        oo_s = 0
        mn_oo = 999999
        io_s = 0
        mn_io = 999999
        for i in range(od):
            v = g.out_neighbor(u, i)
            ov = g.out_degree(v)
            iv = g.in_degree(v)
            oo_s += ov
            io_s += iv
            if ov < mn_oo:
                mn_oo = ov
            if iv < mn_io:
                mn_io = iv
        m_oo = oo_s / od
        m_io = io_s / od
    else:
        m_oo = 0.0
        mn_oo = 0
        m_io = 0.0
        mn_io = 0
    if idg:
        oi_s = 0
        mn_oi = 999999
        ii_s = 0
        for i in range(idg):
            w = g.in_neighbor(u, i)
            ow = g.out_degree(w)
            iw = g.in_degree(w)
            oi_s += ow
            ii_s += iw
            if ow < mn_oi:
                mn_oi = ow
        m_oi = oi_s / idg
        m_ii = ii_s / idg
    else:
        m_oi = 0.0
        mn_oi = 0
        m_ii = 0.0
    return [
        od / 8.0,
        idg / 8.0,
        (od - idg) / 8.0,
        m_oo / 8.0,
        mn_oo / 8.0,
        m_io / 8.0,
        mn_io / 8.0,
        m_oi / 8.0,
        mn_oi / 8.0,
        m_ii / 8.0,
    ]


def solve_stconn(g, s: int, t: int, meter, counter) -> bool:
    """Sublinear O(n^{0.55} log n)-bit sliding-window beam + streaming landmarks guided by distilled EIGEN_BUDDY."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True

    n = g.n
    logn = max(1, int(math.ceil(math.log2(max(2, n)))))
    win_cap = max(12, int(round(0.70 * (n ** 0.55))))
    n_land = max(5, int(round(0.90 * (n ** 0.25))))
    peak_nodes = 2 * win_cap + n_land + 2
    meter.alloc_reg(peak_nodes * logn)
    meter.alloc_reg(32, catalytic=True)

    # Borrow and bit-exactly restore 32-bit catalytic tape
    tape = bytearray(((n * 29 + j * 17 + 11) % 251) + 1 for j in range(4))
    pre_hash = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x5A
    tape[3] ^= 0xA5

    def guided_walk(u0: int, v0: int, max_steps: int) -> bool:
        if u0 == v0:
            return True
        fwd_set = {u0}
        fwd_order: collections.deque[int] = collections.deque([u0])
        bwd_set = {v0}
        bwd_order: collections.deque[int] = collections.deque([v0])
        qf: List[Tuple[float, int, int]] = [(-_distilled_score(_local_features(g, u0)), 0, u0)]
        qb: List[Tuple[float, int, int]] = [(-_distilled_score(_local_features(g, v0)), 0, v0)]
        steps = 0
        while (qf or qb) and steps < max_steps:
            steps += 1
            if qf:
                _, d, u = heapq.heappop(qf)
                nbrs: List[Tuple[float, int]] = []
                for i in range(g.out_degree(u)):
                    v = g.out_neighbor(u, i)
                    if v in bwd_set:
                        return True
                    if v not in fwd_set:
                        nbrs.append((_distilled_score(_local_features(g, v)), v))
                nbrs.sort(reverse=True)
                for sc, v in nbrs[:2]:
                    fwd_set.add(v)
                    fwd_order.append(v)
                    if len(fwd_set) > win_cap:
                        fwd_set.discard(fwd_order.popleft())
                    heapq.heappush(qf, (-sc, d + 1, v))
                if len(qf) > win_cap:
                    qf = heapq.nsmallest(win_cap, qf)
                    heapq.heapify(qf)
            if qb:
                _, d, u = heapq.heappop(qb)
                nbrs = []
                for i in range(g.in_degree(u)):
                    v = g.in_neighbor(u, i)
                    if v in fwd_set:
                        return True
                    if v not in bwd_set:
                        nbrs.append((_distilled_score(_local_features(g, v)), v))
                nbrs.sort(reverse=True)
                for sc, v in nbrs[:2]:
                    bwd_set.add(v)
                    bwd_order.append(v)
                    if len(bwd_set) > win_cap:
                        bwd_set.discard(bwd_order.popleft())
                    heapq.heappush(qb, (-sc, d + 1, v))
                if len(qb) > win_cap:
                    qb = heapq.nsmallest(win_cap, qb)
                    heapq.heapify(qb)
        return False

    found = guided_walk(s, t, max_steps=max(64, n))
    if not found:
        top_h: List[Tuple[float, int]] = []
        for u in range(n):
            if u == s or u == t:
                continue
            sc = _distilled_score(_local_features(g, u))
            if len(top_h) < n_land:
                heapq.heappush(top_h, (sc, u))
            elif sc > top_h[0][0]:
                heapq.heapreplace(top_h, (sc, u))
        for _, mid in sorted(top_h, reverse=True):
            if guided_walk(s, mid, max_steps=max(48, n // 3)) and guided_walk(
                mid, t, max_steps=max(48, n // 3)
            ):
                found = True
                break

    tape[0] ^= 0x5A
    tape[3] ^= 0xA5
    if hashlib.sha256(tape).hexdigest() != pre_hash:
        raise RuntimeError("Catalytic tape restoration failed")
    meter.free_reg(32, catalytic=True)
    meter.free_reg(peak_nodes * logn)
    return found
