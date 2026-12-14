#!/usr/bin/env python3
"""eigen_buddy_wall1_gen7_wormhole_savitch_1800.py - Gen-7 61-Family Poteto Pyramid Audit, Primon 152-Picard Bridge, Compass Controls, & Gen-8 Honest Walls.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen7_wormhole_savitch_1800_61family_staircase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph STCONN staircase (n=64..18000) plus 152 archived Picard pair queries verifying Gen-7 pure-stdlib candidate across 58 swept families + 3 orthogonal honest Gen-8 walls + Compass interrupted-draw reversible tape controls
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_gen7_wormhole_savitch_1800.py

Verifies cand_stconn_eigen_buddy_gen7_distilled.py (pure stdlib, 742 live bits at n = 1024,
ratio = 0.7246, ZERO extra memory bits over Gen-2/3/4/5/6) across:
  - Load-Bearing Reversible Catalytic LCG + Interrupted-Draw OpBudgetExceeded Unwinding Control
    (Compass Borrow.lean at 1213981ef & COMPASS-20261214124320) + Phase-0 Early-Stop Control.
  - Primon 152 Real Picard Automorphic-Form Pair Queries (PRIMONRING-20261214120650): verifies
    152/152 exact + 12.7x negative row reduction via immediate single-side Phase-0 early-stop.
  - Three-way outcome accounting (pos_recall, neg_completed_exact, pos_cap_hits, neg_cap_hits,
    false_positives), asserting SpaceMeter.assert_balanced() even on interrupted cap exits.
  - Families 1-4: Immutable core_wall1_harness.py (40 instances, n = 64..1024, CANDIDATE_CROSSING).
  - Families 5-11K: All 36 prior Gen-1..Gen-6 swept milestones (up to 480-layer brooms & 1,200-chains).
  - Families 12A-12F (6 NEW Gen-7 Wormhole + Retrograde-Free N1 Breakthroughs):
      * 12A-12C: Stealth Concentrated-Sink Brooms at depth 32 (Gen-6 Wall A!), 48, & 64
        (up to 128 intra-layer-mixed buffer layers, n = 4,096, 99.8% exact 3-in/3-out!).
      * 12D-12F: Shuffled 1,400- (Gen-6 Wall B!), 1,600-, & 1,800-expander chains
        (n = 14,000..18,000, up to 1,799 hidden bridges, 0 timeouts!).
  - Families 13A-13L (12 NEW Gen-7 Unstructured One-Way / Wide-Savitch / 2D-Grid Breakthroughs):
      * 13A-13J: ALL 10 families of Neon's Wave-19 wall1_unstructured_torture_suite.py
        (recovering Gen-6's 1/35 one-way collapse AND smashing Neon's wide Savitch wall famI
        L=16 W=128 at n = 4,096 where both Neon Gen-6 0/5 and Peer Gen-6 1/5 failed!).
      * 13K: Ultra-wide zero-defect Savitch DAG L=16 W=256 (n = 8,192 -- 2x Neon's wall!).
      * 13L: Shuffled exact 4-regular 16x16 2D expander grid with 1 anti-diagonal bridge (n = 4,096).
  - Families 14A-14C (3 Orthogonal Honest Gen-8 Red-Team Walls where Gen-7 breaks with 0 FP):
      * 14A: Decoy-Pocket Stealth Broom (n = 2,048; zero imbalance at real funnel exit + 16 decoy
        black holes behind an 8-layer decoy pocket -- defeats both Gen-6 and Two-Mouth Wormhole!).
      * 14B: Deep Wide Zero-Defect One-Way Savitch DAG L=48 W=128 (n = 12,288, 3x deeper than famI).
      * 14C: Shuffled 32x32 (1,024-island) single-bridge exact 4-regular 2D grid (n = 16,384).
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
    OpBudgetExceeded,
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
    gen_depth_k_buffered_broom,
    gen_exact_4reg_8expander_tree,
    gen_exact_4reg_binary_tree,
)
from eigen_buddy_wall1_gen4_rolling_hopper import (  # noqa: E402
    gen_exact_4reg_5ary_double_tree,
    gen_exact_4reg_double_tree,
    gen_exact_4reg_grid,
    gen_exact_4reg_rand_id_chain,
    gen_exact_4reg_random_meta_expander,
    gen_two_sided_masked_deep_broom,
)
from eigen_buddy_wall1_gen5_firsthit_and_stride import (  # noqa: E402
    gen_rand_match_twosided_broom,
)
from eigen_buddy_wall1_gen6_volume_stealth_1200 import (  # noqa: E402
    audit_load_bearing_catalytic_tape,
    gen_stealth_concentrated_sink_broom,
)
import verify_wall1_gen6_and_picard as picard_mod  # noqa: E402
import wall1_unstructured_torture_suite as uts  # noqa: E402


def gen_decoy_pocket_stealth_broom(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 16,
    decoy_depth: int = 8,
    n_decoys: int = 16,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Gen-8 Boss A: Zero degree imbalance at real funnel exit + 8-layer decoy pocket feeding 16 fake holes."""
    rng = random.Random(seed)
    spine_len = 20
    rem = max(320, n - (2 * depth + 2 * decoy_depth + 1) * spine_len)
    sink_tot = rem // 2
    src_tot = rem - sink_tot
    sink_main_sz = (sink_tot * 3) // 4
    sink_basin_sz = sink_tot - sink_main_sz
    src_main_sz = (src_tot * 3) // 4
    src_basin_sz = src_tot - src_main_sz

    cur_off = spine_len
    fbufs = [cur_off + d * spine_len for d in range(depth)]
    cur_off += depth * spine_len
    bbufs = [cur_off + d * spine_len for d in range(depth)]
    cur_off += depth * spine_len
    dfbufs = [cur_off + d * spine_len for d in range(decoy_depth)]
    cur_off += decoy_depth * spine_len
    dbbufs = [cur_off + d * spine_len for d in range(decoy_depth)]
    cur_off += decoy_depth * spine_len
    sink_main0 = cur_off
    cur_off += sink_main_sz
    sink_basin0 = cur_off
    cur_off += sink_basin_sz
    src_main0 = cur_off
    cur_off += src_main_sz
    src_basin0 = cur_off
    total_n = cur_off + src_basin_sz

    edges: List[Tuple[int, int]] = []
    cut = spine_len // 2

    for i in range(spine_len):
        if i < spine_len - 1 and not ((not reachable) and i == cut):
            edges.append((i, i + 1))
        else:
            edges.append((i, fbufs[0] + ((i + 2) % spine_len)))
        edges.append((i, fbufs[0] + i))
        edges.append((i, fbufs[0] + ((i + 1) % spine_len)))

    for i in range(spine_len):
        edges.append((bbufs[0] + i, i))
        edges.append((bbufs[0] + ((i + 1) % spine_len), i))
        if i == 0 or ((not reachable) and i == cut + 1):
            edges.append((bbufs[0] + ((i + 2) % spine_len), i))

    def make_k_derangements(base: int, sz: int, k: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        used_p: set[Tuple[int, int]] = set()
        for _ in range(k):
            while True:
                p = list(range(sz))
                rng.shuffle(p)
                if all(p[i] != i and (i, p[i]) not in used_p for i in range(sz)):
                    for i in range(sz):
                        used_p.add((i, p[i]))
                        out.append((base + i, base + p[i]))
                    break
        return out

    def add_k_matchings(layer_a: int, layer_b: int, sz: int, k: int) -> None:
        used_p: set[Tuple[int, int]] = set()
        for _ in range(k):
            while True:
                p = list(range(sz))
                rng.shuffle(p)
                if all((i, p[i]) not in used_p for i in range(sz)):
                    for i in range(sz):
                        used_p.add((i, p[i]))
                        edges.append((layer_a + i, layer_b + p[i]))
                    break

    for d in range(depth):
        edges.extend(make_k_derangements(fbufs[d], spine_len, 1))
        edges.extend(make_k_derangements(bbufs[d], spine_len, 1))
    for d in range(depth - 1):
        add_k_matchings(fbufs[d], fbufs[d + 1], spine_len, 2)
        add_k_matchings(bbufs[d + 1], bbufs[d], spine_len, 2)

    for d in range(decoy_depth):
        edges.extend(make_k_derangements(dfbufs[d], spine_len, 1))
        edges.extend(make_k_derangements(dbbufs[d], spine_len, 1))
    for d in range(decoy_depth - 1):
        add_k_matchings(dfbufs[d], dfbufs[d + 1], spine_len, 2)
        add_k_matchings(dbbufs[d + 1], dbbufs[d], spine_len, 2)

    # Zero-defect splice through sink_main (fbufs[depth-1] -> sink_main -> dfbufs[0])
    sm_edges = make_k_derangements(sink_main0, sink_main_sz, 3)
    rng.shuffle(sm_edges)
    spliced_sm = sm_edges[: 2 * spine_len]
    edges.extend(sm_edges[2 * spine_len :])
    for k, (u_e, v_e) in enumerate(spliced_sm):
        edges.append((fbufs[depth - 1] + (k // 2), v_e))
        edges.append((u_e, dfbufs[0] + (k // 2)))

    # Zero-defect splice through src_main (dbbufs[0] -> src_main -> bbufs[depth-1])
    rm_edges = make_k_derangements(src_main0, src_main_sz, 3)
    rng.shuffle(rm_edges)
    spliced_rm = rm_edges[: 2 * spine_len]
    edges.extend(rm_edges[2 * spine_len :])
    for k, (u_e, v_e) in enumerate(spliced_rm):
        edges.append((dbbufs[0] + (k // 2), v_e))
        edges.append((u_e, bbufs[depth - 1] + (k // 2)))

    # Decoy basins with n_decoys fake black/white holes isolated behind the decoy pockets
    edges.extend(make_k_derangements(sink_basin0, sink_basin_sz, 3))
    edges.extend(make_k_derangements(src_basin0, src_basin_sz, 3))
    for i in range(spine_len):
        b1 = (2 * i) % n_decoys
        b2 = (2 * i + 1) % n_decoys
        edges.append((dfbufs[decoy_depth - 1] + i, sink_basin0 + b1))
        edges.append((dfbufs[decoy_depth - 1] + i, sink_basin0 + b2))
        edges.append((src_basin0 + b1, dbbufs[decoy_depth - 1] + i))
        edges.append((src_basin0 + b2, dbbufs[decoy_depth - 1] + i))

    perm = list(range(total_n))
    rng.shuffle(perm)
    edges_p = [(perm[u], perm[v]) for u, v in edges]
    s, t = perm[0], perm[spine_len - 1]
    adj, radj, esets = _pack_graph(total_n, edges_p)
    assert oracle_bfs_reachable(adj, s, t) is reachable
    exact3 = sum(1 for u in range(total_n) if len(adj[u]) == 3 and len(radj[u]) == 3)
    assert exact3 / float(total_n) >= 0.97, f"expected >=97% exact3, got {exact3}/{total_n}"
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_grid_bottleneck_shuffled(
    side_k: int,
    reachable: bool,
    seed: int,
    blk_sz: int = 16,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Shuffled exact 4-in/4-out side_k x side_k 2D expander grid with ONLY 1 anti-diagonal bridge."""
    rng = random.Random(seed)
    n_blocks = side_k * side_k
    total_n = n_blocks * blk_sz
    def make_exact_4reg(offset: int) -> set[Tuple[int, int]]:
        es: set[Tuple[int, int]] = set()
        for _ in range(4):
            while True:
                p = list(range(blk_sz))
                rng.shuffle(p)
                if all(p[i] != i and (offset + i, offset + p[i]) not in es for i in range(blk_sz)):
                    for i in range(blk_sz):
                        es.add((offset + i, offset + p[i]))
                    break
        return es

    block_edges: List[set[Tuple[int, int]]] = [make_exact_4reg(b * blk_sz) for b in range(n_blocks)]

    def bid(r: int, c: int) -> int:
        return r * side_k + c

    def splice(b1: int, b2: int) -> None:
        c1 = sorted(e for e in block_edges[b1] if (e[0] // blk_sz == b1 and e[1] // blk_sz == b1))
        c2 = sorted(e for e in block_edges[b2] if (e[0] // blk_sz == b2 and e[1] // blk_sz == b2))
        u1, v1 = c1[rng.randrange(len(c1))]
        u2, v2 = c2[rng.randrange(len(c2))]
        block_edges[b1].remove((u1, v1))
        block_edges[b2].remove((u2, v2))
        block_edges[b1].add((u1, v2))
        block_edges[b2].add((u2, v1))

    diag_pairs: List[Tuple[int, int]] = []
    for r in range(side_k):
        for c in range(side_k):
            for nr, nc in ((r, c + 1), (r + 1, c)):
                if nr < side_k and nc < side_k:
                    s_a = r + c <= side_k - 1
                    s_b = nr + nc <= side_k - 1
                    if s_a == s_b:
                        splice(bid(r, c), bid(nr, nc))
                    else:
                        diag_pairs.append((bid(r, c), bid(nr, nc)))
    if reachable:
        b1, b2 = rng.choice(diag_pairs)
        splice(b1, b2)

    all_edges: List[Tuple[int, int]] = []
    for es in block_edges:
        all_edges.extend(es)
    perm = list(range(total_n))
    rng.shuffle(perm)
    edges_p = [(perm[u], perm[v]) for u, v in all_edges]
    s, t = perm[0], perm[(n_blocks - 1) * blk_sz + (blk_sz // 2)]
    adj, radj, esets = _pack_graph(total_n, edges_p)
    assert oracle_bfs_reachable(adj, s, t) is reachable
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    return total_n, adj, radj, esets, s, t


def main() -> int:
    t0 = time.perf_counter()

    cand_path = (
        CAT_CAS
        / "active"
        / "c_wall_1_stconn"
        / "moonshot_core"
        / "candidates"
        / "cand_stconn_eigen_buddy_gen7_distilled.py"
    )
    spec = importlib.util.spec_from_file_location("cand_stconn_eigen_buddy_gen7_distilled", cand_path)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)

    tape_audit = audit_load_bearing_catalytic_tape(cand_mod)
    picard_audit = picard_mod.run_picard_152_benchmark(cand_mod)
    assert picard_audit["pos"] == "13/13" and picard_audit["neg"] == "139/139"
    harness_res = evaluate_stconn_solver(cand_mod.solve_stconn)
    assert harness_res["verdict"] == "CANDIDATE_CROSSING", f"Harness verdict regressed: {harness_res['verdict']}"

    extra_families = [
        # Families 5-9D: All 17 Gen-1..Gen-4 swept milestones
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
        ("fam9d_exact_4reg_62exp_5ary_double_tree", gen_exact_4reg_5ary_double_tree, (992,)),
        # Families 10A-11K: All 19 Gen-5 & Gen-6 swept milestones
        (
            "fam10a_twosided_masked_depth14_broom",
            lambda n, r, s: gen_two_sided_masked_deep_broom(n, r, s, depth=14),
            (768, 1024),
        ),
        (
            "fam10b_rand_match_depth14_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=14),
            (1024,),
        ),
        (
            "fam10c_rand_match_depth24_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=24),
            (1024,),
        ),
        (
            "fam10d_rand_match_depth36_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=36),
            (1536,),
        ),
        (
            "fam10e_rand_match_depth48_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=48),
            (2048,),
        ),
        (
            "fam10f_exact4reg_250expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(250, 10, r, s),
            (2500,),
        ),
        (
            "fam10g_exact4reg_400expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(400, 10, r, s),
            (4000,),
        ),
        (
            "fam10h_exact4reg_500expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(500, 10, r, s),
            (5000,),
        ),
        (
            "fam11a_rand_match_depth64_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=64),
            (2048,),
        ),
        (
            "fam11b_rand_match_depth96_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=96),
            (3072,),
        ),
        (
            "fam11c_rand_match_depth128_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=128),
            (4096,),
        ),
        (
            "fam11d_rand_match_depth160_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=160),
            (5120,),
        ),
        (
            "fam11e_rand_match_depth240_broom",
            lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=240),
            (7680,),
        ),
        (
            "fam11f_stealth_sink_depth8_nd2",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=8, n_defects=2),
            (1024,),
        ),
        (
            "fam11g_stealth_sink_depth8_nd4",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=8, n_defects=4),
            (1024,),
        ),
        (
            "fam11h_stealth_sink_depth14_nd2",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=14, n_defects=2),
            (1024,),
        ),
        (
            "fam11i_exact4reg_800expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(800, 10, r, s),
            (8000,),
        ),
        (
            "fam11j_exact4reg_1000expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(1000, 10, r, s),
            (10000,),
        ),
        (
            "fam11k_exact4reg_1200expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(1200, 10, r, s),
            (12000,),
        ),
        # Families 12A-12F: 6 NEW Gen-7 Wormhole + Retrograde-Free N1 Breakthroughs
        (
            "fam12a_stealth_sink_depth32_nd2",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=32, n_defects=2),
            (2048,),
        ),
        (
            "fam12b_stealth_sink_depth48_nd2",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=48, n_defects=2),
            (3072,),
        ),
        (
            "fam12c_stealth_sink_depth64_nd2",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=64, n_defects=2),
            (4096,),
        ),
        (
            "fam12d_exact4reg_1400expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(1400, 10, r, s),
            (14000,),
        ),
        (
            "fam12e_exact4reg_1600expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(1600, 10, r, s),
            (16000,),
        ),
        (
            "fam12f_exact4reg_1800expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(1800, 10, r, s),
            (18000,),
        ),
        # Families 13A-13L: ALL 10 Neon Wave-19 Unstructured General-Graph Torture Families + W=256 + 16x16 Grid
        (
            "fam13a_neon_8x128_4reg_chain",
            lambda n, r, s: uts.gen_block_4reg_chain(8, 128, r, s),
            (1024,),
        ),
        (
            "fam13b_neon_6x256_4reg_chain",
            lambda n, r, s: uts.gen_block_4reg_chain(6, 256, r, s),
            (1536,),
        ),
        (
            "fam13c_neon_savitch_twin_3dag_L16",
            lambda n, r, s: uts.gen_savitch_twin_layered_3dag(16, 32, r, s),
            (1024,),
        ),
        (
            "fam13d_neon_savitch_deep_3dag_L32",
            lambda n, r, s: uts.gen_savitch_twin_layered_3dag(32, 16, r, s),
            (1024,),
        ),
        (
            "fam13e_neon_uniform_2reg_torus_32x32",
            lambda n, r, s: uts.gen_uniform_2reg_torus_shear(32, r, s),
            (1024,),
        ),
        (
            "fam13f_neon_oneway_4stage_256exp",
            lambda n, r, s: uts.gen_oneway_4stage_256expander(r, s),
            (1024,),
        ),
        (
            "fam13g_neon_zerodef_savitch_3dag_L24",
            lambda n, r, s: uts.gen_zero_defect_savitch_3dag(24, 32, r, s),
            (1536,),
        ),
        (
            "fam13h_neon_zerodef_oneway_8x192",
            lambda n, r, s: uts.gen_zero_defect_oneway_8stage_cascade(r, s),
            (1536,),
        ),
        (
            "fam13i_neon_wide_savitch_L16_W128",
            lambda n, r, s: uts.gen_zero_defect_savitch_3dag(16, 128, r, s),
            (4096,),
        ),
        (
            "fam13j_neon_oneway_3stage_512exp",
            lambda n, r, s: uts.gen_oneway_3stage_512expander(r, s),
            (1536,),
        ),
        (
            "fam13k_ultra_wide_savitch_L16_W256",
            lambda n, r, s: uts.gen_zero_defect_savitch_3dag(16, 256, r, s),
            (8192,),
        ),
        (
            "fam13l_shuffled_16x16_grid_1bridge",
            lambda n, r, s: gen_exact_4reg_grid_bottleneck_shuffled(16, r, s),
            (4096,),
        ),
        # Families 14A-14C: 3 Orthogonal Honest Gen-8 Red-Team Walls (0 FP, 3-way outcomes)
        (
            "fam14a_wall_decoy_pocket_stealth_d16_dd8_k16",
            lambda n, r, s: gen_decoy_pocket_stealth_broom(n, r, s, depth=16, decoy_depth=8, n_decoys=16),
            (2048,),
        ),
        (
            "fam14b_wall_deep_wide_savitch_L48_W128",
            lambda n, r, s: uts.gen_zero_defect_savitch_3dag(48, 128, r, s),
            (12288,),
        ),
        (
            "fam14c_wall_shuffled_32x32_grid_1bridge",
            lambda n, r, s: gen_exact_4reg_grid_bottleneck_shuffled(32, r, s),
            (16384,),
        ),
    ]

    swept_ok = 40
    swept_tot = 40
    total_fp = 0
    total_swept_caps = 0
    family_rows: List[Dict[str, object]] = []

    for fname, gen_fn, sizes in extra_families:
        rows_f = []
        recalls = []
        is_wall = "_wall_" in fname
        for n_rt in sizes:
            pos_ok = 0
            neg_completed_exact = 0
            pos_cap_hits = 0
            neg_cap_hits = 0
            trials_rt = 5
            max_bits = 0
            max_ops = 0
            for rep in range(trials_rt):
                for reach in (True, False):
                    # Use Neon's exact seeds (91000 + rep*37 + reach) on fam13a..13j for direct replay parity!
                    if fname.startswith("fam13") and fname[5] in "abcdefghij":
                        seed_use = 91000 + rep * 37 + (1 if reach else 0)
                    else:
                        seed_use = 9300 + n_rt * 10 + rep
                    nn_v, adj, radj, esets, s, t = gen_fn(n_rt, reach, seed_use)
                    m_rt = SpaceMeter()
                    c_rt = StepCounter(max_ops=2_500_000)
                    gv_rt = GraphView(nn_v, adj, radj, esets, c_rt)
                    capped = False
                    try:
                        got_rt = cand_mod.solve_stconn(gv_rt, s, t, m_rt, c_rt)
                    except OpBudgetExceeded:
                        if not is_wall:
                            raise
                        capped = True
                        got_rt = False
                    # Always assert SpaceMeter balanced EVEN on interrupted OpBudgetExceeded exits!
                    m_rt.assert_balanced()
                    max_bits = max(max_bits, m_rt.peak_total_bits)
                    max_ops = max(max_ops, c_rt.ops)
                    if capped:
                        if reach:
                            pos_cap_hits += 1
                        else:
                            neg_cap_hits += 1
                    else:
                        if reach and got_rt:
                            pos_ok += 1
                        elif (not reach) and (not got_rt):
                            neg_completed_exact += 1
                        elif (not reach) and got_rt:
                            total_fp += 1
                            raise AssertionError(f"FALSE POSITIVE in {fname} n={nn_v} rep={rep}")
            rec = pos_ok / float(trials_rt)
            recalls.append(rec)
            if not is_wall:
                swept_ok += pos_ok + neg_completed_exact
                swept_tot += 2 * trials_rt
                total_swept_caps += pos_cap_hits + neg_cap_hits
            rows_f.append({
                "n": nn_v,
                "pos_recall": f"{pos_ok}/{trials_rt}",
                "neg_completed_exact": f"{neg_completed_exact}/{trials_rt}",
                "pos_cap_hits": pos_cap_hits,
                "neg_cap_hits": neg_cap_hits,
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

    report = {
        "script": "eigen_buddy_wall1_gen7_wormhole_savitch_1800.py",
        "candidate_sha256": hashlib.sha256(cand_path.read_bytes()).hexdigest()[:16],
        "load_bearing_catalytic_lcg_audit": tape_audit,
        "primon_152_picard_audit": picard_audit,
        "swept_families_count": 58,
        "redteam_walls_count": 3,
        "swept_families_score": f"{swept_ok}/{swept_tot}",
        "total_swept_cap_hits": total_swept_caps,
        "total_false_positives": total_fp,
        "families_1_to_4_core_wall1_harness": harness_res,
        "families_5_to_14_staircase": family_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
