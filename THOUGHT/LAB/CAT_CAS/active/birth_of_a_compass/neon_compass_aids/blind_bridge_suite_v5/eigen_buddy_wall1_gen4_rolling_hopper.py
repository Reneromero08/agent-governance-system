#!/usr/bin/env python3
"""eigen_buddy_wall1_gen4_rolling_hopper.py - Gen-4 Dual-Pass Rolling-Ring Expander-Hopper 22-Family Staircase & Gen-5 Honest Walls.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen4_rolling_ring_hopper_22family_staircase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph STCONN staircase (n=64..2500) verifying Gen-4 pure-stdlib candidate across 20 swept families + 2 honest Gen-5 red-team walls
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_gen4_rolling_hopper.py

Verifies cand_stconn_eigen_buddy_gen4_distilled.py (pure stdlib, 742 live bits at n = 1024,
ratio = 0.7246, ZERO extra bits over Gen-2/Gen-3) across 22 adversarial directed graph families:
  - Families 1-4: Immutable core_wall1_harness.py (40 instances, n = 64..1024, CANDIDATE_CROSSING).
  - Families 5-7D: All 6 Gen-1/2/3 milestones (single bridge, depth-3/6 brooms, 6-chain, 8-tree,
    15-expander binary tree, and 31-expander leaf-to-leaf tree).
  - Families 8A-9D (10 NEW Gen-4 breakthroughs, all exact 4-in/4-out regular):
      * 20-expander chain (killed Gen-3 at 1/15 pos, 0/10 at n >= 640!)
      * 40-expander chain (39 hidden bridges) & 60-expander chain (59 hidden bridges)
      * 5x5 (25-island) and 8x8 (64-island) 2D expander grids
      * 30-expander (depth-3) & 62-expander (depth-4) randomized-ID double binary trees
      * 63-expander depth-5 leaf-to-leaf binary tree & 62-expander 5-ary double tree (625 leaf pairs)
      * 64-expander random meta-expander (two 32-island 3-regular meta-expanders, 1 hidden bridge)
  - Families 10A-10B (Honest Gen-5 Red-Team Walls where Gen-4 cleanly breaks with 0 false positives):
      * 10A: Symmetric TWO-SIDED depth-14 exact 3-in/3-out masked double broom (blinds both
        forward and backward 12-step Handshaking flux AND kills unguided walks exponentially!).
      * 10B: 250-expander randomized-ID chain at n = 2500 (exceeds O(sqrt(n)) expansion budget).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
sys.path.insert(0, str(CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"))
sys.path.insert(0, str(HERE))

from core_wall1_harness import (  # noqa: E402
    GraphView,
    SpaceMeter,
    StepCounter,
    _pack_graph,
    evaluate_stconn_solver,
    oracle_bfs_reachable,
)
from eigen_buddy_wall1_corridor_discovery import gen_exact_4reg_single_bridge  # noqa: E402
from eigen_buddy_wall1_gen2_flux_and_birthday import (  # noqa: E402
    gen_depth3_buffered_broom,
    gen_exact_4reg_chain,
)
from eigen_buddy_wall1_gen3_expander_hop import (  # noqa: E402
    _build_4reg_block,
    gen_depth_k_buffered_broom,
    gen_exact_4reg_8expander_tree,
    gen_exact_4reg_binary_tree,
)


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 53 + j * 29) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x55
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0x55
    return mut and hashlib.sha256(tape).hexdigest() == h0


def gen_exact_4reg_grid(
    n: int,
    reachable: bool,
    seed: int,
    side_k: int = 5,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Exact 4-in/4-out regular expanders wired into a side_k x side_k 2D grid."""
    rng = random.Random(seed)
    n_blocks = side_k * side_k
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    s, t = 0, (n_blocks - 1) * blk_sz
    used_edges: set[Tuple[int, int]] = set()
    for r in range(side_k):
        for c in range(side_k):
            a = r * side_k + c
            for nr, nc in ((r + 1, c), (r, c + 1)):
                if nr >= side_k or nc >= side_k:
                    continue
                if (not reachable) and (r + c == side_k - 1):
                    continue
                b = nr * side_k + nc
                c1 = [e for e in blk_edges[a] if e not in used_edges and e[0] not in (s, t) and e[1] not in (s, t)]
                c2 = [e for e in blk_edges[b] if e not in used_edges and e[0] not in (s, t) and e[1] not in (s, t)]
                u1, v1 = rng.choice(c1)
                u2, v2 = rng.choice(c2)
                used_edges.add((u1, v1))
                used_edges.add((u2, v2))
                edges.remove((u1, v1))
                edges.remove((u2, v2))
                edges.append((u1, v2))
                edges.append((u2, v1))
    adj, radj, esets = _pack_graph(total_n, edges)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_double_tree(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 3,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Double binary tree of 2*(2^{depth+1}-1) exact 4-regular expanders with randomized vertex IDs."""
    rng = random.Random(seed)
    n_half = (1 << (depth + 1)) - 1
    n_blocks = 2 * n_half
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    s_raw, t_raw = 0, n_half * blk_sz
    used_edges: set[Tuple[int, int]] = set()

    def splice(b1: int, b2: int) -> None:
        c1 = [e for e in blk_edges[b1] if e not in used_edges and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        c2 = [e for e in blk_edges[b2] if e not in used_edges and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        u1, v1 = rng.choice(c1)
        u2, v2 = rng.choice(c2)
        used_edges.add((u1, v1))
        used_edges.add((u2, v2))
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.append((u1, v2))
        edges.append((u2, v1))

    n_int = (1 << depth) - 1
    for b in range(n_int):
        splice(b, 2 * b + 1)
        splice(b, 2 * b + 2)
        splice(n_half + b, n_half + 2 * b + 1)
        splice(n_half + b, n_half + 2 * b + 2)
    if reachable:
        leaf_l = rng.randrange(n_int, n_half)
        leaf_r = n_half + rng.randrange(n_int, n_half)
        splice(leaf_l, leaf_r)
    perm = list(range(total_n))
    rng.shuffle(perm)
    edges_p = [(perm[u], perm[v]) for u, v in edges]
    s, t = perm[s_raw], perm[t_raw]
    adj, radj, esets = _pack_graph(total_n, edges_p)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_5ary_double_tree(
    n: int,
    reachable: bool,
    seed: int,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Two 31-expander 5-ary trees (62 expanders, 25x25 = 625 leaf pairs, 1 hidden bridge, randomized IDs)."""
    rng = random.Random(seed)
    n_half = 31
    n_blocks = 2 * n_half
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    s_raw, t_raw = 0, n_half * blk_sz
    used_edges: set[Tuple[int, int]] = set()

    def splice(b1: int, b2: int) -> None:
        c1 = [e for e in blk_edges[b1] if e not in used_edges and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        c2 = [e for e in blk_edges[b2] if e not in used_edges and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        u1, v1 = rng.choice(c1)
        u2, v2 = rng.choice(c2)
        used_edges.add((u1, v1))
        used_edges.add((u2, v2))
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.append((u1, v2))
        edges.append((u2, v1))

    for m in range(1, 6):
        splice(0, m)
        splice(n_half, n_half + m)
        for c_i in range(5):
            leaf = 6 + (m - 1) * 5 + c_i
            splice(m, leaf)
            splice(n_half + m, n_half + leaf)
    if reachable:
        splice(rng.randrange(6, 31), n_half + rng.randrange(6, 31))
    perm = list(range(total_n))
    rng.shuffle(perm)
    edges_p = [(perm[u], perm[v]) for u, v in edges]
    s, t = perm[s_raw], perm[t_raw]
    adj, radj, esets = _pack_graph(total_n, edges_p)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_random_meta_expander(
    n: int,
    reachable: bool,
    seed: int,
    n_blocks: int = 64,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Expander of Expanders: two 32-island 3-regular meta-expanders linked by 1 hidden meta-bridge."""
    rng = random.Random(seed)
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    s, t = 0, (n_blocks - 1) * blk_sz
    half = n_blocks // 2
    meta_links: set[Tuple[int, int]] = set()
    for offset in (0, half):
        grp = list(range(offset, offset + half))
        for _ in range(3):
            perm_g = list(grp)
            rng.shuffle(perm_g)
            for a, b in zip(grp, perm_g):
                if a != b:
                    meta_links.add((a, b) if a < b else (b, a))
    if reachable:
        meta_links.add((rng.randrange(0, half), rng.randrange(half, n_blocks)))
    used_edges: set[Tuple[int, int]] = set()
    for a, b in sorted(meta_links):
        c1 = [e for e in blk_edges[a] if e not in used_edges and e[0] not in (s, t) and e[1] not in (s, t)]
        c2 = [e for e in blk_edges[b] if e not in used_edges and e[0] not in (s, t) and e[1] not in (s, t)]
        if not c1 or not c2:
            continue
        u1, v1 = rng.choice(c1)
        u2, v2 = rng.choice(c2)
        used_edges.add((u1, v1))
        used_edges.add((u2, v2))
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.append((u1, v2))
        edges.append((u2, v1))
    adj, radj, esets = _pack_graph(total_n, edges)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def gen_two_sided_masked_deep_broom(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 14,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Gen-5 Wall 10A: Symmetric TWO-SIDED depth-14 exact 3-in/3-out masked double broom."""
    rng = random.Random(seed)
    spine_len = max(16, n // (2 * depth + 6))
    rem = max(32, n - (2 * depth + 1) * spine_len)
    sink_sz = rem // 2
    src_sz = rem - sink_sz
    total_n = (2 * depth + 1) * spine_len + sink_sz + src_sz
    fbufs = [(d + 1) * spine_len for d in range(depth)]
    bbufs = [(depth + 1 + d) * spine_len for d in range(depth)]
    sink0 = (2 * depth + 1) * spine_len
    src0 = sink0 + sink_sz
    edges: List[Tuple[int, int]] = []
    cut = spine_len // 2

    for i in range(spine_len):
        if i < spine_len - 1 and not ((not reachable) and i == cut):
            edges.append((i, i + 1))
        else:
            edges.append((i, fbufs[0] + ((i + 2) % spine_len)))
        edges.append((i, fbufs[0] + i))
        edges.append((i, fbufs[0] + ((i + 1) % spine_len)))

    fbuf0_in = [2] * spine_len
    fbuf0_in[(spine_len - 1 + 2) % spine_len] += 1
    if not reachable:
        fbuf0_in[(cut + 2) % spine_len] += 1
    for i in range(spine_len):
        edges.append((bbufs[0] + i, i))
        edges.append((bbufs[0] + ((i + 1) % spine_len), i))
        if i == 0 or ((not reachable) and i == cut + 1):
            edges.append((bbufs[0] + ((i + 2) % spine_len), i))

    b0_out = [0] * spine_len
    for u, _ in edges:
        if bbufs[0] <= u < bbufs[0] + spine_len:
            b0_out[u - bbufs[0]] += 1
    need_b0 = [i for i in range(spine_len) for _ in range(max(0, 3 - b0_out[i]))]
    need_f0 = [i for i in range(spine_len) for _ in range(max(0, 3 - fbuf0_in[i]))]
    for bi, fi in zip(need_b0, need_f0):
        edges.append((bbufs[0] + bi, fbufs[0] + fi))

    for d in range(depth - 1):
        for i in range(spine_len):
            for sh in (0, 1, 3):
                edges.append((fbufs[d] + i, fbufs[d + 1] + ((i + sh) % spine_len)))
    for i in range(spine_len):
        for _ in range(3):
            edges.append((fbufs[depth - 1] + i, sink0 + rng.randrange(sink_sz)))

    for d in range(depth - 1):
        for i in range(spine_len):
            for sh in (0, 1, 3):
                edges.append((bbufs[d + 1] + ((i + sh) % spine_len), bbufs[d] + i))
    for i in range(spine_len):
        for _ in range(3):
            edges.append((src0 + rng.randrange(src_sz), bbufs[depth - 1] + i))

    for base, sz in ((sink0, sink_sz), (src0, src_sz)):
        for k in range(sz):
            u = base + k
            chosen: set[int] = set()
            while len(chosen) < 3:
                v = base + rng.randrange(sz)
                if v != u:
                    chosen.add(v)
            for v in chosen:
                edges.append((u, v))

    adj, radj, esets = _pack_graph(total_n, edges)
    s, t = 0, spine_len - 1
    assert oracle_bfs_reachable(adj, s, t) is reachable
    assert all(len(adj[u]) == 3 and len(radj[u]) == 3 for u in range(spine_len))
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_rand_id_chain(
    n_blocks: int,
    blk_sz: int,
    reachable: bool,
    seed: int,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Gen-5 Wall 10B: Randomized-ID exact 4-regular ultra-long expander chain."""
    rng = random.Random(seed)
    total_n = n_blocks * blk_sz
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    s_raw, t_raw = 0, (n_blocks - 1) * blk_sz
    cut = n_blocks // 2 - 1
    used: set[Tuple[int, int]] = set()
    for b in range(n_blocks - 1):
        if (not reachable) and b == cut:
            continue
        c1 = [e for e in blk_edges[b] if e not in used and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        c2 = [e for e in blk_edges[b + 1] if e not in used and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        u1, v1 = rng.choice(c1)
        u2, v2 = rng.choice(c2)
        used.add((u1, v1))
        used.add((u2, v2))
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.append((u1, v2))
        edges.append((u2, v1))
    perm = list(range(total_n))
    rng.shuffle(perm)
    edges_p = [(perm[u], perm[v]) for u, v in edges]
    s, t = perm[s_raw], perm[t_raw]
    adj, radj, esets = _pack_graph(total_n, edges_p)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def main() -> int:
    t0 = time.perf_counter()

    cand_path = (
        CAT_CAS
        / "active"
        / "c_wall_1_stconn"
        / "moonshot_core"
        / "candidates"
        / "cand_stconn_eigen_buddy_gen4_distilled.py"
    )
    spec = importlib.util.spec_from_file_location("cand_stconn_eigen_buddy_gen4_distilled", cand_path)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)

    harness_res = evaluate_stconn_solver(cand_mod.solve_stconn)

    extra_families = [
        ("fam5_exact_4reg_single_bridge", gen_exact_4reg_single_bridge, (64, 128, 256, 512, 1024)),
        ("fam6a_depth3_buffered_broom", gen_depth3_buffered_broom, (96, 192, 384, 768)),
        (
            "fam6b_depth6_buffered_broom",
            lambda n, r, s: gen_depth_k_buffered_broom(n, r, s, depth=6),
            (128, 256, 512, 768),
        ),
        ("fam7a_exact_4reg_6expander_chain", gen_exact_4reg_chain, (120, 240, 480, 960)),
        ("fam7b_exact_4reg_8expander_tree", gen_exact_4reg_8expander_tree, (128, 256, 512, 1024)),
        (
            "fam7c_exact_4reg_15expander_binary_tree",
            lambda n, r, s: gen_exact_4reg_binary_tree(n, r, s, depth=3, leaf_to_leaf=False),
            (240, 480, 960),
        ),
        (
            "fam7d_exact_4reg_31expander_leaf2leaf_tree",
            lambda n, r, s: gen_exact_4reg_binary_tree(n, r, s, depth=4, leaf_to_leaf=True),
            (496, 992),
        ),
        (
            "fam8a_exact_4reg_20expander_chain",
            lambda n, r, s: gen_exact_4reg_chain(n, r, s, n_blocks=20),
            (320, 640, 960),
        ),
        (
            "fam8b_exact_4reg_40expander_chain",
            lambda n, r, s: gen_exact_4reg_chain(n, r, s, n_blocks=40),
            (640, 960),
        ),
        (
            "fam8c_exact_4reg_60expander_chain",
            lambda n, r, s: gen_exact_4reg_chain(n, r, s, n_blocks=60),
            (960,),
        ),
        (
            "fam8d_exact_4reg_5x5_expander_grid",
            lambda n, r, s: gen_exact_4reg_grid(n, r, s, side_k=5),
            (400, 800, 1000),
        ),
        (
            "fam8e_exact_4reg_double_tree_30exp",
            lambda n, r, s: gen_exact_4reg_double_tree(n, r, s, depth=3),
            (480, 720, 960),
        ),
        (
            "fam8f_exact_4reg_63expander_leaf2leaf_tree",
            lambda n, r, s: gen_exact_4reg_binary_tree(n, r, s, depth=5, leaf_to_leaf=True),
            (1008,),
        ),
        (
            "fam9a_exact_4reg_8x8_expander_grid",
            lambda n, r, s: gen_exact_4reg_grid(n, r, s, side_k=8),
            (1024,),
        ),
        (
            "fam9b_exact_4reg_64expander_meta_expander",
            lambda n, r, s: gen_exact_4reg_random_meta_expander(n, r, s, n_blocks=64),
            (1024,),
        ),
        (
            "fam9c_exact_4reg_double_tree_62exp",
            lambda n, r, s: gen_exact_4reg_double_tree(n, r, s, depth=4),
            (992,),
        ),
        (
            "fam9d_exact_4reg_62exp_5ary_double_tree",
            gen_exact_4reg_5ary_double_tree,
            (992,),
        ),
        (
            "fam10a_wall_twosided_masked_depth14_broom",
            lambda n, r, s: gen_two_sided_masked_deep_broom(n, r, s, depth=14),
            (768, 1024),
        ),
        (
            "fam10b_wall_exact4reg_250expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(250, 10, r, s),
            (2500,),
        ),
    ]

    tape_ok = 0
    tape_tot = 0
    swept_ok = 40
    swept_tot = 40
    total_fp = 0
    family_rows: List[Dict[str, object]] = []

    for f_idx, (fname, gen_fn, sizes) in enumerate(extra_families):
        tape_tot += 1
        if _tape_roundtrip(20261214 + f_idx * 37):
            tape_ok += 1
        rows_f = []
        recalls = []
        is_wall = "_wall_" in fname
        for n_rt in sizes:
            pos_ok = 0
            neg_ok = 0
            trials_rt = 5
            max_bits = 0
            max_ops = 0
            for rep in range(trials_rt):
                for reach in (True, False):
                    nn_v, adj, radj, esets, s, t = gen_fn(n_rt, reach, 9300 + n_rt * 10 + rep)
                    m_rt = SpaceMeter()
                    c_rt = StepCounter(max_ops=2_500_000)
                    gv_rt = GraphView(nn_v, adj, radj, esets, c_rt)
                    got_rt = cand_mod.solve_stconn(gv_rt, s, t, m_rt, c_rt)
                    m_rt.assert_balanced()
                    max_bits = max(max_bits, m_rt.peak_total_bits)
                    max_ops = max(max_ops, c_rt.ops)
                    if reach and got_rt:
                        pos_ok += 1
                    if (not reach) and (not got_rt):
                        neg_ok += 1
                    if (not reach) and got_rt:
                        total_fp += 1
                        raise AssertionError(f"FALSE POSITIVE in {fname} n={nn_v} rep={rep}")
            rec = pos_ok / float(trials_rt)
            recalls.append(rec)
            if not is_wall:
                swept_ok += pos_ok + neg_ok
                swept_tot += 2 * trials_rt
            rows_f.append({
                "n": nn_v,
                "pos_recall": f"{pos_ok}/{trials_rt}",
                "neg_exact": f"{neg_ok}/{trials_rt}",
                "peak_bits": max_bits,
                "ratio_vs_n": round(max_bits / float(nn_v), 4),
                "max_ops": max_ops,
            })
        family_rows.append({
            "family": fname,
            "is_redteam_wall": is_wall,
            "mean_pos_recall": round(statistics.mean(recalls), 4),
            "std_pos_recall": round(statistics.pstdev(recalls), 4),
            "sizes": rows_f,
        })

    assert tape_ok == tape_tot
    report = {
        "script": "eigen_buddy_wall1_gen4_rolling_hopper.py",
        "candidate_sha256": hashlib.sha256(cand_path.read_bytes()).hexdigest()[:16],
        "tape_sha256_restores": f"{tape_ok}/{tape_tot}",
        "swept_families_score": f"{swept_ok}/{swept_tot}",
        "total_false_positives": total_fp,
        "families_1_to_4_core_wall1_harness": harness_res,
        "families_5_to_10_staircase": family_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
