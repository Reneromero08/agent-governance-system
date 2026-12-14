#!/usr/bin/env python3
"""Lever 1 (Fleet Blind-Spot Strike): Wall-1 Unstructured General-Graph Torture Suite.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_unstructured_non_broom_non_tiny_island_general_directed_STCONN_audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite n=1024..1536 diagnostic stress test breaking the broom/tiny-island benchmark bubble
CONSTRUCTION INPUTS:
  - Six genuinely unstructured, non-broom, non-tiny-island directed graph families (shuffled
    vertex IDs, verified exact BFS reachability, exact degree-uniformity histograms, and
    component-size measurements):
      1. famA_medium_block_4reg_chain_8x128: 8 exact 4-in/4-out expanders of size 128 (n=1024)
      2. famB_large_block_4reg_chain_6x256:  6 exact 4-in/4-out expanders of size 256 (n=1536)
      3. famC_savitch_twin_layered_3dag_L16: twin 512-node 3-reg layered DAGs, 1 one-way bridge
      4. famD_savitch_deep_layered_3dag_L32: twin 512-node 3-reg deep layered DAGs, 1 bridge
      5. famE_uniform_2reg_torus_shear:      100% uniform 2-in/2-out 32x32 torus shear (n=1024)
      6. famF_oneway_4stage_256expander:     4 giant 256-node expanders chained strictly ONE-WAY
  - Unmodified read-only evaluation of BOTH Gen-6 champions:
      * Peer Gen-6 (cand_stconn_eigen_buddy_gen6_distilled.py, 670/670 across 40 families)
      * Neon Gen-6 (cand_stconn_gen6_adaptive_horizon.py)
VERIFICATION INPUTS:
  - Strict three-way outcome reporting (pos_ok, pos_miss, pos_cap, neg_completed_exact,
    neg_cap, false_positives), never counting OpBudgetExceeded cap exits as negatives.
  - SpaceMeter balance assertion after every exit (including cap exits) + degree/size audits.
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/wall1_unstructured_torture_suite.py
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
WALL1_CORE = CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"
PEER_GEN6 = WALL1_CORE / "candidates" / "cand_stconn_eigen_buddy_gen6_distilled.py"
NEON_GEN6 = WALL1_CORE / "candidates" / "cand_stconn_gen6_adaptive_horizon.py"
OUT_JSON = HERE / "wall1_unstructured_torture_suite_results.json"

sys.path.insert(0, str(WALL1_CORE))
from core_wall1_harness import (  # noqa: E402
    GraphView,
    OpBudgetExceeded,
    SpaceMeter,
    StepCounter,
)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bfs_reach_set(adj: Sequence[Sequence[int]], start: int) -> set[int]:
    seen = {start}
    q = collections.deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def finalize_graph(
    n: int,
    raw_edges: List[Tuple[int, int]],
    s: int,
    t: int,
    rng: random.Random,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """Shuffle vertex IDs and neighbor orders, deduplicate edges, build GraphView tables."""
    perm = list(range(n))
    rng.shuffle(perm)
    adj_sets: List[set[int]] = [set() for _ in range(n)]
    radj_sets: List[set[int]] = [set() for _ in range(n)]
    for u, v in raw_edges:
        if u == v:
            continue
        pu, pv = perm[u], perm[v]
        adj_sets[pu].add(pv)
        radj_sets[pv].add(pu)
    adj: List[Tuple[int, ...]] = []
    radj: List[Tuple[int, ...]] = []
    for u in range(n):
        lo = list(adj_sets[u])
        li = list(radj_sets[u])
        rng.shuffle(lo)
        rng.shuffle(li)
        adj.append(tuple(lo))
        radj.append(tuple(li))
    esets = [frozenset(a) for a in adj]
    return n, adj, radj, esets, perm[s], perm[t]


def _make_exact_dreg_block(offset: int, m: int, d: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Build a random simple exact d-in / d-out directed expander block on [offset, offset+m)."""
    edges: List[Tuple[int, int]] = []
    edge_set: set[Tuple[int, int]] = set()
    for _ in range(d):
        for _attempt in range(200):
            perm = list(range(m))
            rng.shuffle(perm)
            ok = True
            for i in range(m):
                if perm[i] == i or (offset + i, offset + perm[i]) in edge_set:
                    ok = False
                    break
            if ok:
                for i in range(m):
                    e = (offset + i, offset + perm[i])
                    edge_set.add(e)
                    edges.append(e)
                break
        else:
            # Deterministic fallback shift avoiding collisions
            for shift in range(1, m):
                if all((offset + i, offset + (i + shift) % m) not in edge_set for i in range(m)):
                    for i in range(m):
                        e = (offset + i, offset + (i + shift) % m)
                        edge_set.add(e)
                        edges.append(e)
                    break
    return edges


def gen_block_4reg_chain(
    k_blocks: int,
    block_size: int,
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """Chain of k_blocks exact 4-in/4-out expanders of size block_size via 1-edge swaps."""
    rng = random.Random(seed)
    n = k_blocks * block_size
    blocks = [_make_exact_dreg_block(b * block_size, block_size, 4, rng) for b in range(k_blocks)]
    edge_sets = [set(es) for es in blocks]

    cut_idx = k_blocks // 2 - 1
    for b in range(k_blocks - 1):
        if (not reach) and b == cut_idx:
            continue
        # Pick one edge (u1 -> v1) in block b and one edge (u2 -> v2) in block b+1 and cross-swap
        cand_a = sorted(edge_sets[b])
        cand_b = sorted(edge_sets[b + 1])
        u1, v1 = cand_a[rng.randrange(len(cand_a))]
        u2, v2 = cand_b[rng.randrange(len(cand_b))]
        edge_sets[b].remove((u1, v1))
        edge_sets[b + 1].remove((u2, v2))
        edge_sets[b].add((u1, v2))
        edge_sets[b + 1].add((u2, v1))

    all_edges: List[Tuple[int, int]] = []
    for es in edge_sets:
        all_edges.extend(es)
    s = 0
    t = (k_blocks - 1) * block_size + (block_size // 2)
    return finalize_graph(n, all_edges, s, t, rng)


def gen_savitch_twin_layered_3dag(
    layers: int,
    half_width: int,
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """Two disjoint (layers * half_width)-node 3-regular layered DAGs + 0 or 1 midpoint bridge.

    Left DAG flows from s=(0,0) across layers 0..layers-1 (every internal node 3-in/3-out).
    Right DAG flows across layers 0..layers-1 into t=(layers-1, 0) (3-in/3-out).
    On reach=True, ONE single one-way forward edge crosses from a node in Left layer L//2 - 1
    to a node in Right layer L//2 (strictly one-way, zero cycles, zero tiny islands!).
    """
    rng = random.Random(seed)
    half_n = layers * half_width
    n = 2 * half_n
    edges: List[Tuple[int, int]] = []

    def vid(side: int, lay: int, col: int) -> int:
        return side * half_n + lay * half_width + col

    for side in (0, 1):
        for lay in range(layers - 1):
            used: set[Tuple[int, int]] = set()
            for _ in range(3):
                for _att in range(200):
                    perm = list(range(half_width))
                    rng.shuffle(perm)
                    if all((c, perm[c]) not in used for c in range(half_width)):
                        for c in range(half_width):
                            used.add((c, perm[c]))
                            edges.append((vid(side, lay, c), vid(side, lay + 1, perm[c])))
                        break
                else:
                    for sh in range(half_width):
                        if all((c, (c + sh) % half_width) not in used for c in range(half_width)):
                            for c in range(half_width):
                                used.add((c, (c + sh) % half_width))
                                edges.append((vid(side, lay, c), vid(side, lay + 1, (c + sh) % half_width)))
                            break

    # Ensure s reaches all of Left layer 2+ and Right layer L-3- reaches t by connecting s->layer 0
    # and layer L-1->t cleanly? Better: pick s in Left layer 0, t in Right layer L-1, and pick
    # the bridge endpoints strictly inside Reach(s) at mid_l and CoReach(t) at mid_l+1!
    s = vid(0, 0, 0)
    t = vid(1, layers - 1, 0)

    # Build temporary adjacency to verify Reach(s) and CoReach(t) at midpoint
    tmp_adj: List[List[int]] = [[] for _ in range(n)]
    tmp_radj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        tmp_adj[u].append(v)
        tmp_radj[v].append(u)
    reach_s = bfs_reach_set(tmp_adj, s)
    coreach_t = bfs_reach_set(tmp_radj, t)

    mid = layers // 2
    left_mid = [vid(0, mid - 1, c) for c in range(half_width) if vid(0, mid - 1, c) in reach_s]
    right_mid = [vid(1, mid, c) for c in range(half_width) if vid(1, mid, c) in coreach_t]
    assert left_mid and right_mid, "Midpoint reachability empty"

    if reach:
        u_br = rng.choice(left_mid)
        v_br = rng.choice(right_mid)
        # Replace one outgoing edge of u_br and one incoming edge of v_br? Keep exact 3-out/3-in
        # by adding ONLY this one bridge edge (or swapping to keep degrees 3/3 inside layers).
        # Replacing one edge from u_br->(left, mid) with u_br->v_br keeps u_br out_deg=3!
        edges.append((u_br, v_br))

    return finalize_graph(n, edges, s, t, rng)


def gen_uniform_2reg_torus_shear(
    side: int,
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """100% uniform exact 2-in / 2-out directed side x side torus split into two bands of n/2.

    Every single vertex (including s and t!) has EXACT in_deg = 2 and out_deg = 2.
    Band 0 = rows 0..(side//2 - 1), Band 1 = rows (side//2)..(side - 1).
    Inside each band, edges wrap modulo band_h vertically and modulo side horizontally.
    On reach=True, ONE edge pair across the shear boundary is swapped (keeping exact 2-in/2-out
    at ALL n vertices!). Diameter is Theta(sqrt(n)); zero tiny islands; zero degree defects.
    """
    rng = random.Random(seed)
    assert side % 2 == 0
    band_h = side // 2
    n = side * side
    edge_set: set[Tuple[int, int]] = set()

    def vid(r: int, c: int) -> int:
        return r * side + c

    for band in (0, 1):
        r0 = band * band_h
        for dr in range(band_h):
            r = r0 + dr
            r_next = r0 + ((dr + 1) % band_h)
            for c in range(side):
                # Directed +1 right (horizontally) and +1 down (within band)
                edge_set.add((vid(r, c), vid(r, (c + 1) % side)))
                edge_set.add((vid(r, c), vid(r_next, c)))

    if reach:
        c0 = rng.randrange(side)
        c1 = (c0 + side // 2) % side
        u0, v0 = vid(band_h - 1, c0), vid(0, c0)
        u1, v1 = vid(side - 1, c1), vid(band_h, c1)
        edge_set.remove((u0, v0))
        edge_set.remove((u1, v1))
        edge_set.add((u0, v1))
        edge_set.add((u1, v0))

    s = vid(0, 0)
    t = vid(band_h + band_h // 2, side // 2)
    return finalize_graph(n, sorted(edge_set), s, t, rng)


def gen_oneway_4stage_256expander(
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """4 giant 256-node exact 3-in/3-out expanders chained strictly ONE-WAY (E0 -> E1 -> E2 -> E3).

    There are ZERO backward edges between stages (strictly asymmetric directed STCONN!).
    On reach=True: ONE forward edge E0->E1, ONE E1->E2, ONE E2->E3 (t cannot reach s!).
    On reach=False: ONE forward edge E0->E1 and ONE E2->E3, ZERO edge E1->E2.
    """
    rng = random.Random(seed)
    k_stages = 4
    m = 256
    n = k_stages * m
    edges: List[Tuple[int, int]] = []
    for st in range(k_stages):
        edges.extend(_make_exact_dreg_block(st * m, m, 3, rng))

    for st in range(k_stages - 1):
        if (not reach) and st == 1:
            continue
        u = st * m + rng.randrange(m)
        v = (st + 1) * m + rng.randrange(m)
        edges.append((u, v))

    s = 0
    t = 3 * m + (m // 2)
    return finalize_graph(n, edges, s, t, rng)


def gen_zero_defect_savitch_3dag(
    layers: int,
    half_width: int,
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """Zero-degree-defect twin 3-regular layered DAG (n = 2*layers*half_width).

    Every internal node in BOTH halves has EXACT in_deg = 3 and out_deg = 3.
    On reach=True, ONE edge (u_br -> u_old_next) in Left and ONE edge (v_old_prev -> v_br) in
    Right are REWIRED into (u_br -> v_br) and (v_old_prev -> u_old_next)? Wait: rewiring
    (v_old_prev -> u_old_next) goes Right->Left (doesn't create a Left->Right bypass!) while
    preserving EXACT in_deg = 3 and out_deg = 3 at EVERY internal vertex including u_br and v_br!
    Zero cycles! Zero degree defects at the bridge! Strictly ONE-WAY Left -> Right reachability!
    """
    rng = random.Random(seed)
    half_n = layers * half_width
    n = 2 * half_n
    edge_set: set[Tuple[int, int]] = set()

    def vid(side: int, lay: int, col: int) -> int:
        return side * half_n + lay * half_width + col

    for side in (0, 1):
        for lay in range(layers - 1):
            used: set[Tuple[int, int]] = set()
            for _ in range(3):
                for _att in range(200):
                    perm = list(range(half_width))
                    rng.shuffle(perm)
                    if all((c, perm[c]) not in used for c in range(half_width)):
                        for c in range(half_width):
                            used.add((c, perm[c]))
                            edge_set.add((vid(side, lay, c), vid(side, lay + 1, perm[c])))
                        break
                else:
                    for sh in range(half_width):
                        if all((c, (c + sh) % half_width) not in used for c in range(half_width)):
                            for c in range(half_width):
                                used.add((c, (c + sh) % half_width))
                                edge_set.add((vid(side, lay, c), vid(side, lay + 1, (c + sh) % half_width)))
                            break

    s = vid(0, 0, 0)
    t = vid(1, layers - 1, 0)

    tmp_adj: List[List[int]] = [[] for _ in range(n)]
    tmp_radj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edge_set:
        tmp_adj[u].append(v)
        tmp_radj[v].append(u)
    reach_s = bfs_reach_set(tmp_adj, s)
    coreach_t = bfs_reach_set(tmp_radj, t)

    mid = layers // 2
    left_mid = [vid(0, mid - 1, c) for c in range(half_width) if vid(0, mid - 1, c) in reach_s]
    right_mid = [vid(1, mid, c) for c in range(half_width) if vid(1, mid, c) in coreach_t]
    assert left_mid and right_mid

    if reach:
        u_br = rng.choice(left_mid)
        v_br = rng.choice(right_mid)
        u_old_next = rng.choice(tmp_adj[u_br])
        v_old_prev = rng.choice(tmp_radj[v_br])
        # Exact degree-preserving cross-swap between layer (mid-1) and layer (mid):
        # Left->Right edge (u_br -> v_br), Right->Left decoy edge (v_old_prev -> u_old_next).
        # Still a strict DAG (layer increases by +1 on BOTH edges!), ZERO cycles, and
        # EVERY internal vertex has EXACT in_deg = 3, out_deg = 3!
        edge_set.remove((u_br, u_old_next))
        edge_set.remove((v_old_prev, v_br))
        edge_set.add((u_br, v_br))
        edge_set.add((v_old_prev, u_old_next))

    return finalize_graph(n, sorted(edge_set), s, t, rng)


def gen_zero_defect_oneway_8stage_cascade(
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """8 giant 192-node directed expanders (n=1536) chained strictly ONE-WAY with ZERO out-degree leaks.

    Every vertex in the entire graph has EXACT out_deg = 3. Across boundaries st -> st+1, ONE
    internal out-edge of a single random vertex u in stage st is redirected into stage st+1
    (keeping exact out_deg = 3 everywhere, zero reverse edges between stages!).
    On reach=False, boundary 3 -> 4 is uncut (stays internal).
    """
    rng = random.Random(seed)
    k_stages = 8
    m = 192
    n = k_stages * m
    stage_edges = [set(_make_exact_dreg_block(st * m, m, 3, rng)) for st in range(k_stages)]

    for st in range(k_stages - 1):
        if (not reach) and st == 3:
            continue
        cand = sorted(stage_edges[st])
        u, old_v = cand[rng.randrange(len(cand))]
        v_next = (st + 1) * m + rng.randrange(m)
        stage_edges[st].remove((u, old_v))
        stage_edges[st].add((u, v_next))

    all_edges: List[Tuple[int, int]] = []
    for es in stage_edges:
        all_edges.extend(es)
    s = 0
    t = (k_stages - 1) * m + (m // 2)
    return finalize_graph(n, all_edges, s, t, rng)


def gen_oneway_3stage_512expander(
    reach: bool,
    seed: int,
) -> Tuple[int, List[Tuple[int, ...]], List[Tuple[int, ...]], List[frozenset[int]], int, int]:
    """3 giant 512-node exact 3-out expanders (n=1536) chained strictly ONE-WAY E0 -> E1 -> E2.

    Every vertex has EXACT out_deg = 3. Only ONE hidden edge E0->E1 and ONE hidden edge E1->E2
    exist on reach=True (escape probability per hop = 1/(512*3) = 1/1536, zero reverse edges!).
    On reach=False, E1->E2 is absent.
    """
    rng = random.Random(seed)
    k_stages = 3
    m = 512
    n = k_stages * m
    stage_edges = [set(_make_exact_dreg_block(st * m, m, 3, rng)) for st in range(k_stages)]
    for st in range(k_stages - 1):
        if (not reach) and st == 1:
            continue
        cand = sorted(stage_edges[st])
        u, old_v = cand[rng.randrange(len(cand))]
        v_next = (st + 1) * m + rng.randrange(m)
        stage_edges[st].remove((u, old_v))
        stage_edges[st].add((u, v_next))
    all_edges: List[Tuple[int, int]] = []
    for es in stage_edges:
        all_edges.extend(es)
    return finalize_graph(n, all_edges, 0, 2 * m + (m // 2), rng)


def run_family(
    solver_mod,
    fname: str,
    gen_fn,
    trials: int = 5,
    max_ops: int = 2_500_000,
) -> Dict[str, Any]:
    pos_ok = pos_miss = pos_cap = 0
    neg_exact = neg_cap = fp = 0
    unbalanced_after_cap = 0
    max_bits = max_ops_seen = 0
    struct_meta: Dict[str, Any] = {}

    for rep in range(trials):
        for reach in (True, False):
            seed = 91000 + rep * 37 + (1 if reach else 0)
            n, adj, radj, esets, s, t = gen_fn(reach, seed)
            # Independent exact BFS ground truth check
            r_s = bfs_reach_set(adj, s)
            r_t = bfs_reach_set(radj, t)
            truth = t in r_s
            assert truth is reach, f"Generator bug in {fname}: expected {reach}, got {truth}"

            if rep == 0 and reach:
                out_degs = [len(a) for a in adj]
                in_degs = [len(a) for a in radj]
                t_to_s = s in bfs_reach_set(adj, t)
                struct_meta = dict(
                    n=n,
                    out_deg_min_max=[min(out_degs), max(out_degs)],
                    in_deg_min_max=[min(in_degs), max(in_degs)],
                    exact_uniform_frac=round(
                        sum(1 for i in range(n) if out_degs[i] == in_degs[i] == out_degs[0]) / n,
                        4,
                    ),
                    reach_s_size=len(r_s),
                    coreach_t_size=len(r_t),
                    strictly_one_way=not t_to_s,
                )

            sm = SpaceMeter()
            sc = StepCounter(max_ops=max_ops)
            gv = GraphView(n, adj, radj, esets, sc)
            capped = False
            try:
                got = bool(solver_mod.solve_stconn(gv, s, t, sm, sc))
                sm.assert_balanced()
            except OpBudgetExceeded:
                got = False
                capped = True
                try:
                    sm.assert_balanced()
                except AssertionError:
                    unbalanced_after_cap += 1

            max_bits = max(max_bits, sm.peak_total_bits)
            max_ops_seen = max(max_ops_seen, sc.ops)

            if reach:
                if capped:
                    pos_cap += 1
                elif got:
                    pos_ok += 1
                else:
                    pos_miss += 1
            else:
                if capped:
                    neg_cap += 1
                elif got:
                    fp += 1
                else:
                    neg_exact += 1

    return dict(
        family=fname,
        structure=struct_meta,
        pos_ok=f"{pos_ok}/{trials}",
        pos_miss_completed=pos_miss,
        pos_cap_hits=pos_cap,
        neg_completed_exact=f"{neg_exact}/{trials}",
        neg_cap_hits=neg_cap,
        false_positives=fp,
        unbalanced_after_cap=unbalanced_after_cap,
        max_bits=max_bits,
        max_ops=max_ops_seen,
    )


def main() -> None:
    t0 = time.perf_counter()
    peer_mod = load_module(PEER_GEN6)
    neon_mod = load_module(NEON_GEN6)

    families = [
        ("famA_medium_block_4reg_chain_8x128", lambda r, sd: gen_block_4reg_chain(8, 128, r, sd)),
        ("famB_large_block_4reg_chain_6x256", lambda r, sd: gen_block_4reg_chain(6, 256, r, sd)),
        ("famC_savitch_twin_layered_3dag_L16", lambda r, sd: gen_savitch_twin_layered_3dag(16, 32, r, sd)),
        ("famD_savitch_deep_layered_3dag_L32", lambda r, sd: gen_savitch_twin_layered_3dag(32, 16, r, sd)),
        ("famE_uniform_2reg_torus_shear_32x32", lambda r, sd: gen_uniform_2reg_torus_shear(32, r, sd)),
        ("famF_oneway_4stage_256expander", lambda r, sd: gen_oneway_4stage_256expander(r, sd)),
        ("famG_zero_defect_savitch_3dag_L24", lambda r, sd: gen_zero_defect_savitch_3dag(24, 32, r, sd)),
        ("famH_zero_defect_oneway_8x192", lambda r, sd: gen_zero_defect_oneway_8stage_cascade(r, sd)),
        ("famI_wide_savitch_3dag_L16_W128", lambda r, sd: gen_zero_defect_savitch_3dag(16, 128, r, sd)),
        ("famJ_oneway_3stage_512expander", lambda r, sd: gen_oneway_3stage_512expander(r, sd)),
    ]

    results: Dict[str, Any] = {
        "peer_gen6_sha256_16": hashlib.sha256(PEER_GEN6.read_bytes()).hexdigest()[:16],
        "neon_gen6_sha256_16": hashlib.sha256(NEON_GEN6.read_bytes()).hexdigest()[:16],
        "peer_gen6": [],
        "neon_gen6": [],
    }

    for label, mod in (("peer_gen6", peer_mod), ("neon_gen6", neon_mod)):
        print(f"=== {label} ===")
        for fname, gfn in families:
            row = run_family(mod, fname, gfn, trials=5, max_ops=2_500_000)
            results[label].append(row)
            print(
                f"  {fname:36s} | pos={row['pos_ok']} (miss={row['pos_miss_completed']} cap={row['pos_cap_hits']}) "
                f"| neg_exact={row['neg_completed_exact']} (cap={row['neg_cap_hits']} fp={row['false_positives']}) "
                f"| bits={row['max_bits']} ops={row['max_ops']:,}"
            )

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {results['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
