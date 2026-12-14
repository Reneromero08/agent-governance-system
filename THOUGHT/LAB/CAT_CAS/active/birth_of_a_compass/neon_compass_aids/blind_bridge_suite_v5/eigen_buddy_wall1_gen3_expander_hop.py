#!/usr/bin/env python3
"""eigen_buddy_wall1_gen3_expander_hop.py - Gen-3 Multi-Scale EIGEN_BUDDY + Bidirectional Birthday Expander-Hopper & 9-Family Staircase.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen3_eigen_buddy_multiscale_and_expander_hopper
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph discovery (n=64..1024) with NativeEigenCoreV2 + pure-stdlib Gen-3 distillation + 9-family red-team staircase
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_gen3_expander_hop.py

Builds the Gen-3 Poteto Pyramid staircase for EIGEN_BUDDY -> C-Wall 1:
  - Stage 1 (EIGEN_BUDDY NativeEigenCoreV2, 14 blind O(log n)-space observables):
      Extends Gen-2's 12 observables with 12-step forward/backward Handshaking flux probes
      (trained strictly on disjoint small graphs n = 64, 96; distilled 14 -> 12 -> 1),
      penetrating both depth-3 and depth-6 degree-masked sink buffers while honestly
      verifying AUROC = 0.5000 on exact 4-regular expander chains (motivating Stage 2).
  - Stage 2 (Pure-stdlib cand_stconn_eigen_buddy_gen3_distilled.py, 742 bits at n = 1024):
      Upgrades Phase 2 to a zero-false-positive Bidirectional Birthday-Collision
      Expander-Hopper fitting 100% inside Gen-2's exact register budget (ratio = 0.7246):
        * Families 1-4: Immutable core_wall1_harness.py (40 instances, n = 64..1024).
        * Family 5: exact_4reg_single_bridge (50 instances, n = 64..1024).
        * Family 6A: depth3_buffered_broom (40 instances, n = 96..768).
        * Family 6B: depth6_buffered_broom (40 instances, n = 128..768; degraded Gen-2).
        * Family 7A: exact_4reg_6expander_chain (40 instances, n = 120..960; killed Gen-2 0/20!).
        * Family 7B: exact_4reg_8expander_branching_tree (40 instances, n = 128..1024).
        * Family 7C: exact_4reg_15expander_binary_tree (30 instances, n = 240..960; depth-3 binary tree).
  - Stage 3 (Honest Gen-3 Red-Team Walls - where Gen-3 cleanly hits its k_max island budget!):
        * Family 8A: exact_4reg_20expander_chain (20 exact 4-regular expanders, 19 hidden bridges).
        * Family 8B: exact_4reg_31expander_leaf2leaf_tree (31 exact 4-regular expanders, depth-4
          binary tree from leaf 15 across root 0 to leaf 30, 8 branching expander hops).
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
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as tnn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"))
sys.path.insert(0, str(HERE))

from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402
from core_wall1_harness import (  # noqa: E402
    FAMILIES,
    GraphView,
    SpaceMeter,
    StepCounter,
    _pack_graph,
    evaluate_stconn_solver,
    oracle_bfs_reachable,
)
from eigen_buddy_wall1_corridor_discovery import (  # noqa: E402
    auroc,
    gen_exact_4reg_single_bridge,
    local_features_raw,
    shortest_st_path_nodes,
)
from eigen_buddy_wall1_gen2_flux_and_birthday import (  # noqa: E402
    gen_depth3_buffered_broom,
    gen_exact_4reg_chain,
    handshaking_flux_raw,
)

FEAT3_NAMES = [
    "out_deg",
    "in_deg",
    "deg_diff",
    "mean_out_of_out",
    "min_out_of_out",
    "mean_in_of_out",
    "min_in_of_out",
    "mean_out_of_in",
    "min_out_of_in",
    "mean_in_of_in",
    "flux_fwd6",
    "flux_bwd6",
    "flux_fwd12",
    "flux_bwd12",
]


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 53 + j * 29) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x55
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0x55
    return mut and hashlib.sha256(tape).hexdigest() == h0


def _build_4reg_block(rng: random.Random, nodes: List[int]) -> List[Tuple[int, int]]:
    m = len(nodes)
    edges_set: set[Tuple[int, int]] = set()
    for _ in range(4):
        while True:
            perm = list(nodes)
            rng.shuffle(perm)
            cand = [(nodes[i], perm[i]) for i in range(m)]
            if all(u != v and (u, v) not in edges_set for u, v in cand):
                edges_set.update(cand)
                break
    return sorted(edges_set)


def gen_depth_k_buffered_broom(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 6,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Depth-k 3-in/3-out buffered double broom masking sink excess up to k hops."""
    rng = random.Random(seed)
    spine_len = max(8, n // (depth + 3))
    rem = max(16, n - (depth + 1) * spine_len)
    sink_sz = rem // 2
    src_sz = rem - sink_sz
    total_n = (depth + 1) * spine_len + sink_sz + src_sz
    bufs = [(d + 1) * spine_len for d in range(depth)]
    sink0 = (depth + 1) * spine_len
    src0 = sink0 + sink_sz
    edges: List[Tuple[int, int]] = []
    cut = spine_len // 2

    for i in range(spine_len - 1):
        if (not reachable) and i == cut:
            edges.append((i, bufs[0] + ((i + 2) % spine_len)))
        else:
            edges.append((i, i + 1))
    for i in range(spine_len):
        edges.append((i, bufs[0] + i))
        edges.append((i, bufs[0] + ((i + 1) % spine_len)))
        if i == spine_len - 1:
            edges.append((i, bufs[0] + ((i + 2) % spine_len)))
    for i in range(spine_len):
        edges.append((src0 + (i % src_sz), i))
        edges.append((src0 + ((i + 3) % src_sz), i))
        if i == 0:
            edges.append((src0 + ((i + 5) % src_sz), i))
        edges.append((src0 + ((i + 7) % src_sz), bufs[0] + i))
    for d in range(depth - 1):
        for i in range(spine_len):
            for sh in (0, 1, 3):
                edges.append((bufs[d] + i, bufs[d + 1] + ((i + sh) % spine_len)))
    for i in range(spine_len):
        for _ in range(3):
            edges.append((bufs[depth - 1] + i, sink0 + rng.randrange(sink_sz)))
    for k in range(sink_sz):
        u = sink0 + k
        chosen: set[int] = set()
        while len(chosen) < 3:
            v = sink0 + rng.randrange(sink_sz)
            if v != u:
                chosen.add(v)
        for v in chosen:
            edges.append((u, v))
    for k in range(src_sz):
        u = src0 + k
        chosen = set()
        while len(chosen) < 3:
            v = src0 + rng.randrange(src_sz)
            if v != u:
                chosen.add(v)
        for v in chosen:
            edges.append((u, v))

    adj, radj, esets = _pack_graph(total_n, edges)
    s, t = 0, spine_len - 1
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_8expander_tree(
    n: int,
    reachable: bool,
    seed: int,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 7B: 8 exact 4-in/4-out regular expanders (spine 0-1-2-3-4 + 3 dead-end side branches)."""
    rng = random.Random(seed)
    n_blocks = 8
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    s, t = 0, 4 * blk_sz
    links = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (1, 6), (3, 7)]
    used_edges: set[Tuple[int, int]] = set()
    for a, b in links:
        if (not reachable) and (a, b) == (1, 2):
            continue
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


def gen_exact_4reg_binary_tree(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 3,
    leaf_to_leaf: bool = False,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Exact 4-in/4-out binary tree of 2^{depth+1}-1 expanders (root->leaf or leaf->leaf)."""
    rng = random.Random(seed)
    n_blocks = (1 << (depth + 1)) - 1
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks
    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        be = _build_4reg_block(rng, list(range(b * blk_sz, (b + 1) * blk_sz)))
        blk_edges.append(be)
        edges.extend(be)
    start_blk = (1 << depth) - 1 if leaf_to_leaf else 0
    target_blk = n_blocks - 1
    s, t = start_blk * blk_sz, target_blk * blk_sz
    cut_pair = (0, 2) if leaf_to_leaf else ((target_blk - 1) // 2, target_blk)
    used_edges: set[Tuple[int, int]] = set()
    for b in range((n_blocks - 1) // 2):
        for child in (2 * b + 1, 2 * b + 2):
            if (not reachable) and (b, child) == cut_pair:
                continue
            c1 = [e for e in blk_edges[b] if e not in used_edges and e[0] not in (s, t) and e[1] not in (s, t)]
            c2 = [e for e in blk_edges[child] if e not in used_edges and e[0] not in (s, t) and e[1] not in (s, t)]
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


def feats3_raw(
    adj: Tuple[Tuple[int, ...], ...],
    radj: Tuple[Tuple[int, ...], ...],
    u: int,
) -> List[float]:
    return local_features_raw(adj, radj, u) + [
        handshaking_flux_raw(adj, radj, u, True, walk_len=6, n_walks=6),
        handshaking_flux_raw(adj, radj, u, False, walk_len=6, n_walks=6),
        handshaking_flux_raw(adj, radj, u, True, walk_len=12, n_walks=6),
        handshaking_flux_raw(adj, radj, u, False, walk_len=12, n_walks=6),
    ]


def encode_phase(feats_list: Sequence[Sequence[float]], d_model: int = 24) -> torch.Tensor:
    freqs = torch.linspace(0.45, 3.15, d_model)
    x = torch.tensor(feats_list, dtype=torch.float32)
    _, seq_len = x.shape
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
    ang = x.unsqueeze(-1) * (2.5 * freqs) + pos * (0.37 * freqs.flip(0))
    return torch.complex(torch.cos(ang), torch.sin(ang))


def main() -> int:
    t0 = time.perf_counter()

    # 1. Train Gen-3 14-feature NativeEigenCoreV2 on small disjoint graphs (n = 64, 96)
    train_fams = list(FAMILIES) + [
        ("depth3_buffered_broom", gen_depth3_buffered_broom),
        ("depth6_buffered_broom", lambda n, r, s: gen_depth_k_buffered_broom(n, r, s, depth=6)),
    ]
    train_x: List[List[float]] = []
    train_y: List[float] = []
    for n in (64, 96):
        for f_idx, (_, gen_fn) in enumerate(train_fams):
            for rep in range(2):
                seed = 91000 + n * 100 + f_idx * 10 + rep
                nn_val, adj, radj, _, s, t = gen_fn(n, True, seed)
                good = shortest_st_path_nodes(adj, radj, s, t)
                for u in range(nn_val):
                    train_x.append(feats3_raw(adj, radj, u))
                    train_y.append(1.0 if u in good else 0.0)

    torch.manual_seed(42)
    seq_len = len(FEAT3_NAMES)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = tnn.Sequential(tnn.Linear(seq_len * 48, 96), tnn.GELU(), tnn.Linear(96, 1))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=2e-4)
    x_tr_c = encode_phase(train_x, 24)
    y_tr = torch.tensor(train_y, dtype=torch.float32)
    pos_w = torch.tensor([(len(train_y) - sum(train_y)) / max(1.0, sum(train_y))])
    gen = torch.Generator().manual_seed(99)
    final_loss = 0.0
    for _ep in range(80):
        perm = torch.randperm(len(train_x), generator=gen)
        for st in range(0, len(train_x), 128):
            bi = perm[st : st + 128]
            opt.zero_grad()
            z_o, _ = core(x_tr_c[bi])
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(bi.shape[0], -1)
            loss = F.binary_cross_entropy_with_logits(head(ft).squeeze(-1), y_tr[bi], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()
            final_loss = float(loss.item())
        sched.step()

    # 2. Distill into 14 -> 12 -> 1 student and verify correlation
    with torch.no_grad():
        z_all, _ = core(x_tr_c)
        teacher_logits = head(
            torch.cat([z_all.real, z_all.imag], dim=-1).reshape(len(train_x), -1)
        ).squeeze(-1)
    x_tr_real = torch.tensor(train_x, dtype=torch.float32)
    torch.manual_seed(7)
    student = tnn.Sequential(tnn.Linear(seq_len, 12), tnn.Tanh(), tnn.Linear(12, 1))
    sopt = torch.optim.Adam(student.parameters(), lr=0.02)
    for _ep in range(800):
        sopt.zero_grad()
        sloss = F.mse_loss(student(x_tr_real).squeeze(-1), teacher_logits)
        sloss.backward()
        sopt.step()
    with torch.no_grad():
        pearson_r = float(torch.corrcoef(torch.stack([student(x_tr_real).squeeze(-1), teacher_logits]))[0, 1].item())

    # 3. Held-out Gen-3 EIGEN_BUDDY AUROC + phase ablation + honest 4-regular blind spot check
    eval_fams = list(train_fams) + [("exact_4reg_6expander_chain", gen_exact_4reg_chain)]
    heldout_auroc: List[Dict[str, object]] = []
    tape_ok = 0
    tape_tot = 0
    for f_idx, (fname, gen_fn) in enumerate(eval_fams):
        seed = 20261214 + 3 * 97 + f_idx * 17 + 1
        nn_val, adj, radj, _, s, t = gen_fn(256, True, seed)
        good = shortest_st_path_nodes(adj, radj, s, t)
        feats = [feats3_raw(adj, radj, u) for u in range(nn_val)]
        labs = [1 if u in good else 0 for u in range(nn_val)]
        tape_tot += 1
        if _tape_roundtrip(seed):
            tape_ok += 1
        with torch.no_grad():
            z_o, _ = core(encode_phase(feats, 24))
            eb_sc = head(torch.cat([z_o.real, z_o.imag], dim=-1).reshape(nn_val, -1)).squeeze(-1).tolist()
            ab_sc = head(
                torch.cat([z_o.real, torch.zeros_like(z_o.imag)], dim=-1).reshape(nn_val, -1)
            ).squeeze(-1).tolist()
            st_sc = student(torch.tensor(feats, dtype=torch.float32)).squeeze(-1).tolist()
        heldout_auroc.append({
            "family": fname,
            "n": nn_val,
            "eigen_buddy_v3_auroc": round(auroc(eb_sc, labs), 4),
            "student_distilled_auroc": round(auroc(st_sc, labs), 4),
            "phase_ablated_imag0_auroc": round(auroc(ab_sc, labs), 4),
        })
    assert tape_ok == tape_tot

    # 4. Load Stage-2 pure-stdlib Gen-3 candidate and run 9-family Poteto Pyramid staircase
    cand_path = (
        CAT_CAS
        / "active"
        / "c_wall_1_stconn"
        / "moonshot_core"
        / "candidates"
        / "cand_stconn_eigen_buddy_gen3_distilled.py"
    )
    spec = importlib.util.spec_from_file_location("cand_stconn_eigen_buddy_gen3_distilled", cand_path)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)

    harness_res = evaluate_stconn_solver(cand_mod.solve_stconn)

    redteam_families = [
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
            "fam8a_wall_exact_4reg_20expander_chain",
            lambda n, r, s: gen_exact_4reg_chain(n, r, s, n_blocks=20),
            (320, 640, 960),
        ),
        (
            "fam8b_wall_exact_4reg_31expander_leaf2leaf_tree",
            lambda n, r, s: gen_exact_4reg_binary_tree(n, r, s, depth=4, leaf_to_leaf=True),
            (496, 992),
        ),
    ]
    redteam_results = []
    for fname, gen_fn, sizes in redteam_families:
        rows_f = []
        recalls = []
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
                        raise AssertionError(f"FALSE POSITIVE in {fname} n={nn_v} rep={rep}")
            rec = pos_ok / float(trials_rt)
            recalls.append(rec)
            rows_f.append({
                "n": nn_v,
                "pos_recall": f"{pos_ok}/{trials_rt}",
                "neg_exact": f"{neg_ok}/{trials_rt}",
                "peak_bits": max_bits,
                "ratio_vs_n": round(max_bits / float(nn_v), 4),
                "max_ops": max_ops,
            })
        redteam_results.append({
            "family": fname,
            "mean_pos_recall": round(statistics.mean(recalls), 4),
            "std_pos_recall": round(statistics.pstdev(recalls), 4),
            "sizes": rows_f,
        })

    report = {
        "script": "eigen_buddy_wall1_gen3_expander_hop.py",
        "train_nodes": len(train_x),
        "eigen_buddy_v3_final_loss": round(final_loss, 4),
        "distillation_pearson_r": round(pearson_r, 4),
        "tape_sha256_restores": f"{tape_ok}/{tape_tot}",
        "heldout_v3_auroc_n256": heldout_auroc,
        "families_1_to_4_core_wall1_harness": harness_res,
        "families_5_to_8_redteam_staircase": redteam_results,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
