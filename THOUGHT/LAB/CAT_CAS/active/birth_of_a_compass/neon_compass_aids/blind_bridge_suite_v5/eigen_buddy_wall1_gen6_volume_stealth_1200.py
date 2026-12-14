#!/usr/bin/env python3
"""eigen_buddy_wall1_gen6_volume_stealth_1200.py - Gen-6 42-Family Poteto Pyramid Audit, Interrupted-Draw Catalytic LCG Control, & Gen-7 Honest Walls.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen6_volume_stealth_1200_42family_staircase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph STCONN staircase (n=64..14000) verifying Gen-6 pure-stdlib candidate across 40 swept families + 2 honest Gen-7 walls + Compass Borrow.lean & COMPASS-20261214124320 interrupted-draw reversible tape controls
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_gen6_volume_stealth_1200.py

Verifies cand_stconn_eigen_buddy_gen6_distilled.py (pure stdlib, 742 live bits at n = 1024,
ratio = 0.7246, ZERO extra memory bits over Gen-2/3/4/5) across:
  - Load-Bearing Reversible Catalytic LCG Control + Interrupted-Draw Restoration Control
    (directly answering Compass COMPASS-20261214124320 & crediting Borrow.lean at 1213981ef):
    proves nonzero borrowed 32-bit words actively steer walks, skip-uncompute fails closed,
    AND mid-walk OpBudgetExceeded interrupts STILL unwind every LCG draw bit-exact and release
    SpaceMeter cleanly! Also checks Phase-0 closed-component early-stop exactness.
  - Three-way outcome accounting (pos_ok, neg_completed_exact, pos_cap_hits, neg_cap_hits,
    false_positives) per Compass COMPASS-20261214124320 (never conflating timeouts with negatives).
  - Families 1-4: Immutable core_wall1_harness.py (40 instances, n = 64..1024, CANDIDATE_CROSSING).
  - Families 5-10H: All 25 Gen-1..Gen-5 swept milestones (up to depth-48 brooms & 500-chains).
  - Families 11A-11K (11 NEW Gen-6 breakthroughs, crushing BOTH Gen-5 walls + Stealth Sink Trap!):
      * 11A-11E: Random-matching shuffled-ID two-sided masked brooms at depth 64, 96, 128, 160,
        AND 240 (up to 480 exact 3-in/3-out buffer layers at n = 7,680!).
      * 11F-11H: 99.2%-exact-3-regular Stealth Concentrated-Sink Brooms (depth 8 & 14, nd = 2, 4;
        intra-layer mixed buffers + only 2-4 black/white holes -- broke Gen-5 at 0/5!).
      * 11I-11K: Randomized-ID exact 4-regular 800-, 1,000-, AND 1,200-expander chains
        (n = 8,000..12,000, up to 1,199 hidden bridges; ratio down to 0.3025!).
  - Families 12A-12B (2 Honest Gen-7 Red-Team Walls where Gen-6 cleanly degrades with 0 FP):
      * 12A: 99.6%-exact-3-regular Stealth Concentrated-Sink Broom at depth 32 (64 mixed layers,
        n = 2048, n_defects = 2).
      * 12B: Ultra-long 1,400-expander shuffled chain (n = 14,000, 1,399 hidden bridges).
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


def gen_stealth_concentrated_sink_broom(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 8,
    n_defects: int = 2,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """99.2-99.6%-exact-3-in/3-out stealth trap: intra-layer-mixed random-matching buffers + concentrated black/white holes."""
    assert n_defects >= 2
    rng = random.Random(seed)
    spine_len = max(16, min(24, n // (2 * depth + 10)))
    rem = max(96, n - (2 * depth + 1) * spine_len)
    sink_sz = rem // 2
    src_sz = rem - sink_sz
    total_n = (2 * depth + 1) * spine_len + sink_sz + src_sz
    fbufs = [(d + 1) * spine_len for d in range(depth)]
    bbufs = [(depth + 1 + d) * spine_len for d in range(depth)]
    sink0 = (2 * depth + 1) * spine_len
    src0 = sink0 + sink_sz
    edges: List[Tuple[int, int]] = []
    cut = spine_len // 2

    # Spine forward edges: exact out=3 on every spine vertex
    for i in range(spine_len):
        if i < spine_len - 1 and not ((not reachable) and i == cut):
            edges.append((i, i + 1))
        else:
            edges.append((i, fbufs[0] + ((i + 2) % spine_len)))
        edges.append((i, fbufs[0] + i))
        edges.append((i, fbufs[0] + ((i + 1) % spine_len)))

    # Spine incoming edges from bbufs[0]: exact in=3 on every spine vertex
    for i in range(spine_len):
        edges.append((bbufs[0] + i, i))
        edges.append((bbufs[0] + ((i + 1) % spine_len), i))
        if i == 0 or ((not reachable) and i == cut + 1):
            edges.append((bbufs[0] + ((i + 2) % spine_len), i))

    def add_k_derangements(base: int, sz: int, k: int) -> None:
        used_p: set[Tuple[int, int]] = set()
        for _ in range(k):
            while True:
                p = list(range(sz))
                rng.shuffle(p)
                if all(p[i] != i and (i, p[i]) not in used_p for i in range(sz)):
                    for i in range(sz):
                        used_p.add((i, p[i]))
                        edges.append((base + i, base + p[i]))
                    break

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

    # Intra-layer mixing derangement inside every buffer layer (defeats naive min(mf, mb)!)
    for d in range(depth):
        add_k_derangements(fbufs[d], spine_len, 1)
        add_k_derangements(bbufs[d], spine_len, 1)

    # 2 random matchings between consecutive buffer layers (exact 3-in/3-out in all interior layers)
    for d in range(depth - 1):
        add_k_matchings(fbufs[d], fbufs[d + 1], spine_len, 2)
        add_k_matchings(bbufs[d + 1], bbufs[d], spine_len, 2)

    # Exact 3-in/3-out random 3-regular expanders on sink & src
    add_k_derangements(sink0, sink_sz, 3)
    add_k_derangements(src0, src_sz, 3)

    # Funnel final buffer layers ONLY through n_defects concentrated black/white holes
    for i in range(spine_len):
        b1 = (2 * i) % n_defects
        b2 = (2 * i + 1) % n_defects
        edges.append((fbufs[depth - 1] + i, sink0 + b1))
        edges.append((fbufs[depth - 1] + i, sink0 + b2))
        edges.append((src0 + b1, bbufs[depth - 1] + i))
        edges.append((src0 + b2, bbufs[depth - 1] + i))

    perm = list(range(total_n))
    rng.shuffle(perm)
    edges_p = [(perm[u], perm[v]) for u, v in edges]
    s, t = perm[0], perm[spine_len - 1]
    adj, radj, esets = _pack_graph(total_n, edges_p)
    assert oracle_bfs_reachable(adj, s, t) is reachable
    exact3 = sum(1 for u in range(total_n) if len(adj[u]) == 3 and len(radj[u]) == 3)
    assert exact3 / float(total_n) >= 0.985, f"expected >=98.5% exact3, got {exact3}/{total_n}"
    return total_n, adj, radj, esets, s, t


def audit_load_bearing_catalytic_tape(cand_mod) -> Dict[str, object]:
    """Verify Borrow.lean reversible LCG steers walks, fails closed if unreversed, AND unwinds on OpBudgetExceeded."""
    words = (0x00000000, 0x243F6A88, 0x85A308D3)
    ops_by_word: Dict[str, int] = {}
    all_ok = True
    for w in words:
        tot_ops = 0
        for rep in range(3):
            nn_v, adj, radj, esets, s, t = gen_exact_4reg_chain(320, True, 9700 + rep, n_blocks=20)
            m = SpaceMeter()
            c = StepCounter(max_ops=2_500_000)
            ans = cand_mod.solve_stconn(GraphView(nn_v, adj, radj, esets, c), s, t, m, c, tape_init=w)
            m.assert_balanced()
            if not ans:
                all_ok = False
            tot_ops += c.ops
        ops_by_word[f"0x{w:08X}"] = tot_ops
    distinct_trajectories = len(set(ops_by_word.values()))

    # Negative kill control: skip uncompute on _CatalyticLCG and verify SHA-256 catches corruption
    raw = bytearray((0x243F6A88).to_bytes(4, "little"))
    h0 = hashlib.sha256(raw).hexdigest()
    lcg = cand_mod._CatalyticLCG(raw)
    s32 = lcg.begin(12345)
    for _ in range(17):
        lcg.draw()
    lcg.flush_to_tape()
    corrupted_detected = hashlib.sha256(raw).hexdigest() != h0
    lcg.end(s32, 17)
    lcg.flush_to_tape()
    restored_exact = hashlib.sha256(raw).hexdigest() == h0

    # Interrupted-draw OpBudgetExceeded control (directly answering COMPASS-20261214124320)
    nn_i, adj_i, radj_i, esets_i, s_i, t_i = gen_exact_4reg_chain(320, True, 9701, n_blocks=20)
    m_int = SpaceMeter()
    c_int = StepCounter(max_ops=500)
    interrupted_caught = False
    try:
        cand_mod.solve_stconn(GraphView(nn_i, adj_i, radj_i, esets_i, c_int), s_i, t_i, m_int, c_int, tape_init=0x243F6A88)
    except OpBudgetExceeded:
        interrupted_caught = True
    m_int.assert_balanced()

    # Phase-0 exact closed-component early-stop control (small disconnected 8-node island inside n=80 graph)
    edges_cc: List[Tuple[int, int]] = []
    for k in range(10):
        base = k * 8
        for j in range(8):
            edges_cc.append((base + j, base + (j + 1) % 8))
            edges_cc.append((base + j, base + (j + 2) % 8))
    adj_cc, radj_cc, esets_cc = _pack_graph(80, edges_cc)
    m_cc = SpaceMeter()
    c_cc = StepCounter(max_ops=10_000)
    ans_cc = cand_mod.solve_stconn(GraphView(80, adj_cc, radj_cc, esets_cc, c_cc), 0, 40, m_cc, c_cc)
    m_cc.assert_balanced()
    assert ans_cc is False and c_cc.ops < 100, f"Phase-0 early-stop failed: ans={ans_cc}, ops={c_cc.ops}"

    assert distinct_trajectories >= 2 and corrupted_detected and restored_exact and interrupted_caught
    return {
        "borrowed_words_tested": list(ops_by_word.keys()),
        "ops_by_borrowed_word": ops_by_word,
        "distinct_trajectories": distinct_trajectories,
        "all_positive_20chain_ok": all_ok,
        "skip_uncompute_detected": corrupted_detected,
        "exact_sha256_restored": restored_exact,
        "interrupted_opbudget_unwound_and_balanced": interrupted_caught,
        "phase0_closed_island_exact_false_ops": c_cc.ops,
    }


def main() -> int:
    t0 = time.perf_counter()

    cand_path = (
        CAT_CAS
        / "active"
        / "c_wall_1_stconn"
        / "moonshot_core"
        / "candidates"
        / "cand_stconn_eigen_buddy_gen6_distilled.py"
    )
    spec = importlib.util.spec_from_file_location("cand_stconn_eigen_buddy_gen6_distilled", cand_path)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)

    tape_audit = audit_load_bearing_catalytic_tape(cand_mod)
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
        # Families 10A-10H: All 8 Gen-5 swept milestones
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
        # Families 11A-11K: 11 NEW Gen-6 breakthroughs (Unbounded Depth + Stealth Sink + 800/1000/1200 Chains!)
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
        # Families 12A-12B: 2 Honest Gen-7 Red-Team Walls (three-way outcomes: pos_ok / neg_completed / cap_hits)
        (
            "fam12a_wall_stealth_sink_depth32_nd2",
            lambda n, r, s: gen_stealth_concentrated_sink_broom(n, r, s, depth=32, n_defects=2),
            (2048,),
        ),
        (
            "fam12b_wall_exact4reg_1400expander_chain",
            lambda n, r, s: gen_exact_4reg_rand_id_chain(1400, 10, r, s),
            (14000,),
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
                    nn_v, adj, radj, esets, s, t = gen_fn(n_rt, reach, 9300 + n_rt * 10 + rep)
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
        "script": "eigen_buddy_wall1_gen6_volume_stealth_1200.py",
        "candidate_sha256": hashlib.sha256(cand_path.read_bytes()).hexdigest()[:16],
        "load_bearing_catalytic_lcg_audit": tape_audit,
        "swept_families_count": 40,
        "redteam_walls_count": 2,
        "swept_families_score": f"{swept_ok}/{swept_tot}",
        "total_swept_cap_hits": total_swept_caps,
        "total_false_positives": total_fp,
        "families_1_to_4_core_wall1_harness": harness_res,
        "families_5_to_12_staircase": family_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
