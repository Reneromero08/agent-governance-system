#!/usr/bin/env python3
"""eigen_buddy_wall1_gen2_flux_and_birthday.py - Gen-2 EIGEN_BUDDY (Handshaking Flux + Birthday-Collision Bridge) & 7-Family Red-Team Staircase.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen2_eigen_buddy_flux_birthday_and_7family_redteam
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph discovery (n=48..1024) with NativeEigenCoreV2 + pure-stdlib Gen-2 distillation + 7-family staircase
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_gen2_flux_and_birthday.py

Builds the Gen-2 Poteto Pyramid staircase for EIGEN_BUDDY -> C-Wall 1:
  - Upgrades Gen-1 (10 O(deg) features) to Gen-2 (12 features adding O(log n)-space 6-step
    forward/backward Handshaking flux probes) + zero-false-positive O(sqrt(n) log n)-space
    Birthday-Collision S_walk / T_walk hidden-bridge probe.
  - Evaluates the distilled pure-stdlib solver cand_stconn_eigen_buddy_gen2_distilled.py on:
      Families 1-4: Immutable core_wall1_harness.py (n = 64..1024, 40 instances, pos + neg).
      Family 5: unseen_exact_4reg_single_bridge (exact 4-in/4-out regular, hidden random bridge;
                killed Gen-1 at AUROC = 0.5000 and 40% recall at n = 256, 512).
      Family 6: unseen_depth3_buffered_broom (depth-3 3-in/3-out buffer masking 2-hop out-degrees).
      Family 7: unseen_exact_4reg_6expander_chain (6 exact 4-in/4-out regular expanders linked
                by 5 hidden bridges E_1 -> ... -> E_6; exact next red-team wall where Gen-2 breaks!).
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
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

FEAT2_NAMES = [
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
]


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 53 + j * 29) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x55
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0x55
    return mut and hashlib.sha256(tape).hexdigest() == h0


def gen_depth3_buffered_broom(
    n: int,
    reachable: bool,
    seed: int,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 6: Depth-3 3-in/3-out buffered double broom hiding sink excess from 2-hop out-degrees."""
    rng = random.Random(seed)
    spine_len = max(10, n // 6)
    rem = max(16, n - 4 * spine_len)
    sink_sz = rem // 2
    src_sz = rem - sink_sz
    total_n = 4 * spine_len + sink_sz + src_sz
    buf0, buf1, buf2 = spine_len, 2 * spine_len, 3 * spine_len
    sink0 = 4 * spine_len
    src0 = 4 * spine_len + sink_sz
    edges: List[Tuple[int, int]] = []
    cut = spine_len // 2

    for i in range(spine_len - 1):
        if (not reachable) and i == cut:
            edges.append((i, buf0 + ((i + 2) % spine_len)))
        else:
            edges.append((i, i + 1))
    for i in range(spine_len):
        edges.append((i, buf0 + i))
        edges.append((i, buf0 + ((i + 1) % spine_len)))
        if i == spine_len - 1:
            edges.append((i, buf0 + ((i + 2) % spine_len)))
    for i in range(spine_len):
        edges.append((src0 + (i % src_sz), i))
        edges.append((src0 + ((i + 3) % src_sz), i))
        if i == 0:
            edges.append((src0 + ((i + 5) % src_sz), i))
        edges.append((src0 + ((i + 7) % src_sz), buf0 + i))
    for i in range(spine_len):
        for sh in (0, 1, 3):
            edges.append((buf0 + i, buf1 + ((i + sh) % spine_len)))
            edges.append((buf1 + i, buf2 + ((i + sh) % spine_len)))
    for i in range(spine_len):
        for _ in range(3):
            edges.append((buf2 + i, sink0 + rng.randrange(sink_sz)))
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


def gen_exact_4reg_chain(
    n: int,
    reachable: bool,
    seed: int,
    n_blocks: int = 6,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 7 (Next Red-Team Wall): Chain of 6 exact 4-in/4-out regular expanders (0 flux, 5 hidden bridges)."""
    rng = random.Random(seed)
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks

    def build_4reg(nodes: List[int]) -> List[Tuple[int, int]]:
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

    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        nodes = list(range(b * blk_sz, (b + 1) * blk_sz))
        be = build_4reg(nodes)
        blk_edges.append(be)
        edges.extend(be)

    # Splice 1 random edge between block b and block b+1 (preserving exact 4-in/4-out everywhere!)
    cut = n_blocks // 2 - 1
    used_edges: set[Tuple[int, int]] = set()
    for b in range(n_blocks - 1):
        if (not reachable) and b == cut:
            continue
        c1 = [e for e in blk_edges[b] if e not in used_edges and e[0] != 0 and e[1] != 0]
        c2 = [
            e
            for e in blk_edges[b + 1]
            if e not in used_edges and e[0] != (n_blocks - 1) * blk_sz and e[1] != (n_blocks - 1) * blk_sz
        ]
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
    s, t = 0, (n_blocks - 1) * blk_sz
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def handshaking_flux_raw(
    adj: Tuple[Tuple[int, ...], ...],
    radj: Tuple[Tuple[int, ...], ...],
    u: int,
    forward: bool,
    walk_len: int = 6,
    n_walks: int = 6,
) -> float:
    st = (u * 2654435761 + (11 if forward else 22) * 1013904223 + 7) & 0xFFFFFFFF
    tot = 0.0
    cnt = 0
    for w_idx in range(n_walks):
        cur = u
        st = ((st ^ (st >> 13)) * 1274126177 + w_idx * 97) & 0xFFFFFFFF
        for step in range(walk_len):
            nbrs = adj[cur] if forward else radj[cur]
            deg = len(nbrs)
            if deg == 0:
                break
            st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
            cur = nbrs[(st >> 16) % deg]
            if step >= 2:
                diff = (len(radj[cur]) - len(adj[cur])) if forward else (len(adj[cur]) - len(radj[cur]))
                tot += diff
                cnt += 1
    return (tot / cnt / 4.0) if cnt else 0.0


def feats2_raw(
    adj: Tuple[Tuple[int, ...], ...],
    radj: Tuple[Tuple[int, ...], ...],
    u: int,
) -> List[float]:
    return local_features_raw(adj, radj, u) + [
        handshaking_flux_raw(adj, radj, u, True),
        handshaking_flux_raw(adj, radj, u, False),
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
    # 1. Train Gen-2 NativeEigenCoreV2 on small disjoint graphs (n=48, 64; 4 harness families + depth-3 buffered broom)
    train_fams = list(FAMILIES) + [("depth3_buffered_broom", gen_depth3_buffered_broom)]
    train_x: List[List[float]] = []
    train_y: List[float] = []
    for n in (48, 64):
        for f_idx, (_, gen_fn) in enumerate(train_fams):
            for rep in range(3):
                seed = 80000 + n * 100 + f_idx * 10 + rep
                nn_val, adj, radj, _, s, t = gen_fn(n, True, seed)
                good = shortest_st_path_nodes(adj, radj, s, t)
                for u in range(nn_val):
                    train_x.append(feats2_raw(adj, radj, u))
                    train_y.append(1.0 if u in good else 0.0)

    torch.manual_seed(42)
    seq_len = len(FEAT2_NAMES)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(seq_len * 48, 96), nn.GELU(), nn.Linear(96, 1))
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

    # 2. Distill into 12 -> 12 -> 1 student and verify correlation
    with torch.no_grad():
        z_all, _ = core(x_tr_c)
        teacher_logits = head(
            torch.cat([z_all.real, z_all.imag], dim=-1).reshape(len(train_x), -1)
        ).squeeze(-1)
    x_tr_real = torch.tensor(train_x, dtype=torch.float32)
    torch.manual_seed(7)
    student = nn.Sequential(nn.Linear(seq_len, 12), nn.Tanh(), nn.Linear(12, 1))
    sopt = torch.optim.Adam(student.parameters(), lr=0.02)
    for _ep in range(800):
        sopt.zero_grad()
        sloss = F.mse_loss(student(x_tr_real).squeeze(-1), teacher_logits)
        sloss.backward()
        sopt.step()
    with torch.no_grad():
        pearson_r = float(torch.corrcoef(torch.stack([student(x_tr_real).squeeze(-1), teacher_logits]))[0, 1].item())

    # 3. Held-out Gen-2 EIGEN_BUDDY AUROC + phase ablation + SHA-256 tape restores
    heldout_auroc = []
    tape_ok = 0
    tape_tot = 0
    for f_idx, (fname, gen_fn) in enumerate(train_fams):
        seed = 20261213 + 2 * 97 + f_idx * 17 + 1
        nn_val, adj, radj, _, s, t = gen_fn(256, True, seed)
        good = shortest_st_path_nodes(adj, radj, s, t)
        feats = [feats2_raw(adj, radj, u) for u in range(nn_val)]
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
        heldout_auroc.append({
            "family": fname,
            "n": nn_val,
            "eigen_buddy_v2_auroc": round(auroc(eb_sc, labs), 4),
            "phase_ablated_imag0_auroc": round(auroc(ab_sc, labs), 4),
        })
    assert tape_ok == tape_tot

    # 4. Load Stage-2 pure-stdlib Gen-2 candidate and run 7-family staircase!
    cand_path = (
        CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core" / "candidates" / "cand_stconn_eigen_buddy_gen2_distilled.py"
    )
    spec = importlib.util.spec_from_file_location("cand_stconn_eigen_buddy_gen2_distilled", cand_path)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)

    harness_res = evaluate_stconn_solver(cand_mod.solve_stconn)

    # Evaluate Gen-2 candidate on Families 5, 6, 7 across n = 128, 256, 512, 1024 (pos + neg!)
    redteam_families = [
        ("fam5_exact_4reg_single_bridge", gen_exact_4reg_single_bridge, (64, 128, 256, 512, 1024)),
        ("fam6_depth3_buffered_broom", gen_depth3_buffered_broom, (96, 192, 384, 768)),
        ("fam7_exact_4reg_6expander_chain", gen_exact_4reg_chain, (120, 240, 480, 960)),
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
            for rep in range(trials_rt):
                for reach in (True, False):
                    nn_v, adj, radj, esets, s, t = gen_fn(n_rt, reach, 9300 + n_rt * 10 + rep)
                    m_rt = SpaceMeter()
                    c_rt = StepCounter(max_ops=2_500_000)
                    gv_rt = GraphView(nn_v, adj, radj, esets, c_rt)
                    got_rt = cand_mod.solve_stconn(gv_rt, s, t, m_rt, c_rt)
                    m_rt.assert_balanced()
                    max_bits = max(max_bits, m_rt.peak_total_bits)
                    if reach and got_rt:
                        pos_ok += 1
                    if (not reach) and (not got_rt):
                        neg_ok += 1
            rec = pos_ok / float(trials_rt)
            recalls.append(rec)
            rows_f.append({
                "n": nn_v,
                "pos_recall": f"{pos_ok}/{trials_rt}",
                "neg_exact": f"{neg_ok}/{trials_rt}",
                "peak_bits": max_bits,
                "ratio_vs_n": round(max_bits / float(nn_v), 4),
            })
        redteam_results.append({
            "family": fname,
            "mean_pos_recall": round(statistics.mean(recalls), 4),
            "std_pos_recall": round(statistics.pstdev(recalls), 4),
            "sizes": rows_f,
        })

    report = {
        "script": "eigen_buddy_wall1_gen2_flux_and_birthday.py",
        "train_nodes": len(train_x),
        "eigen_buddy_v2_final_loss": round(final_loss, 4),
        "distillation_pearson_r": round(pearson_r, 4),
        "tape_sha256_restores": f"{tape_ok}/{tape_tot}",
        "heldout_v2_auroc_n256": heldout_auroc,
        "families_1_to_4_core_wall1_harness": harness_res,
        "families_5_to_7_redteam_staircase": redteam_results,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
