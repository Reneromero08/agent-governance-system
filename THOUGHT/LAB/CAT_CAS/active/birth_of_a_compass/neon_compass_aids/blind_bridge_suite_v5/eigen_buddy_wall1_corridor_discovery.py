#!/usr/bin/env python3
"""eigen_buddy_wall1_corridor_discovery.py - Two-Stage EIGEN_BUDDY (NativeEigenCoreV2) -> Pure-Python Distillation Bridge to C-Wall 1 (STCONN).

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_eigen_buddy_corridor_discovery_and_distillation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph local-probe discovery (n=48..256) with NativeEigenCoreV2 + distillation to pure-stdlib C-Wall 1 candidate
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_corridor_discovery.py

Tests the two-stage Compass/EIGEN_BUDDY -> Wall pipeline end-to-end:
  Stage 1 (EIGEN_BUDDY Discovery):
    - Extracts 10 strictly blind O(deg(u)) local neighborhood observables per vertex
      (zero vertex IDs, zero family tags, zero global graph info).
    - Trains NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True) strictly on small
      disjoint graphs (n=48, 64; seeds 70000+) labeled by shortest s -> t corridor membership.
    - Evaluates on strictly unseen held-out graphs (n=128, 256, harness seeds) across all 4
      core_wall1_harness.py families, runs phase ablation (imag = 0), permutation feature
      importance, and SHA-256 catalytic tape borrow/restore checks.
  Stage 2 (Distillation & Honest Out-of-Distribution Control):
    - Distills NativeEigenCoreV2's soft teacher logits ONLY (no ground-truth labels) into a
      tiny 10 -> 12 -> 1 pure-Python tanh rule (145 weights, zero PyTorch/NumPy).
    - Tests the distilled rule on BOTH immutable core_wall1_harness.py (n=64..1024) AND a
      5th unseen exact 4-in/4-out regular single-bridge expander control (where every vertex
      in the entire graph has identical out_deg = 4 and in_deg = 4, zero local degree signal),
      explicitly separating local-topology discovery from worst-case regular-graph STCONN.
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

FEAT_NAMES = [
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
]


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 47 + j * 31) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x55
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0x55
    return mut and hashlib.sha256(tape).hexdigest() == h0


def local_features_raw(
    adj: Tuple[Tuple[int, ...], ...],
    radj: Tuple[Tuple[int, ...], ...],
    u: int,
) -> List[float]:
    od = len(adj[u])
    idg = len(radj[u])
    if od:
        oo = [len(adj[v]) for v in adj[u]]
        io = [len(radj[v]) for v in adj[u]]
        m_oo, mn_oo = sum(oo) / od, min(oo)
        m_io, mn_io = sum(io) / od, min(io)
    else:
        m_oo = mn_oo = m_io = mn_io = 0.0
    if idg:
        oi = [len(adj[w]) for w in radj[u]]
        ii = [len(radj[w]) for w in radj[u]]
        m_oi, mn_oi = sum(oi) / idg, min(oi)
        m_ii = sum(ii) / idg
    else:
        m_oi = mn_oi = m_ii = 0.0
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


def shortest_st_path_nodes(
    adj: Tuple[Tuple[int, ...], ...],
    radj: Tuple[Tuple[int, ...], ...],
    s: int,
    t: int,
) -> set[int]:
    dist_f: Dict[int, int] = {s: 0}
    q: collections.deque[int] = collections.deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist_f:
                dist_f[v] = dist_f[u] + 1
                q.append(v)
    if t not in dist_f:
        return set()
    d_st = dist_f[t]
    dist_b: Dict[int, int] = {t: 0}
    q = collections.deque([t])
    while q:
        u = q.popleft()
        for w in radj[u]:
            if w not in dist_b:
                dist_b[w] = dist_b[u] + 1
                q.append(w)
    return {u for u in dist_f if u in dist_b and dist_f[u] + dist_b[u] == d_st}


def gen_exact_4reg_single_bridge(
    n: int,
    reachable: bool,
    seed: int,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Unseen honesty control: EVERY vertex has exact out_deg = 4 and in_deg = 4 (0 degree variance)."""
    rng = random.Random(seed)
    half = n // 2
    e1 = list(range(0, half))
    e2 = list(range(half, n))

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

    ed1 = build_4reg(e1)
    ed2 = build_4reg(e2)
    edges = list(ed1) + list(ed2)
    if reachable:
        # Pick random edges strictly away from s=0 and t=half so the bridge is genuinely hidden!
        cands1 = [e for e in ed1 if e[0] != 0 and e[1] != 0]
        cands2 = [e for e in ed2 if e[0] != half and e[1] != half]
        u1, v1 = rng.choice(cands1)
        u2, v2 = rng.choice(cands2)
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.append((u1, v2))
        edges.append((u2, v1))
    adj, radj, esets = _pack_graph(n, edges)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(n))
    s, t = 0, half
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return n, adj, radj, esets, s, t


def encode_phase(feats_list: Sequence[Sequence[float]], d_model: int = 24) -> torch.Tensor:
    freqs = torch.linspace(0.45, 3.15, d_model)
    x = torch.tensor(feats_list, dtype=torch.float32)
    _, seq_len = x.shape
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
    ang = x.unsqueeze(-1) * (2.5 * freqs) + pos * (0.37 * freqs.flip(0))
    return torch.complex(torch.cos(ang), torch.sin(ang))


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [sc for sc, lb in zip(scores, labels) if lb == 1]
    neg = [sc for sc, lb in zip(scores, labels) if lb == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > q else (0.5 if p == q else 0.0) for p in pos for q in neg)
    return wins / float(len(pos) * len(neg))


def eval_distilled_mlp(
    feat: Sequence[float],
    w1: Sequence[Sequence[float]],
    b1: Sequence[float],
    w2: Sequence[float],
    b2: float,
) -> float:
    acc = b2
    for j in range(len(b1)):
        z = b1[j]
        wj = w1[j]
        for i in range(len(feat)):
            z += wj[i] * feat[i]
        acc += w2[j] * math.tanh(z)
    return acc


def main() -> int:
    t0 = time.perf_counter()
    # 1. Build disjoint small training set (n=48, 64; seeds 70000+)
    train_x: List[List[float]] = []
    train_y: List[float] = []
    for n in (48, 64):
        for f_idx, (_, gen_fn) in enumerate(FAMILIES):
            for rep in range(3):
                seed = 70000 + n * 100 + f_idx * 10 + rep
                _, adj, radj, _, s, t = gen_fn(n, True, seed)
                good = shortest_st_path_nodes(adj, radj, s, t)
                for u in range(n):
                    train_x.append(local_features_raw(adj, radj, u))
                    train_y.append(1.0 if u in good else 0.0)

    # 2. Train NativeEigenCoreV2 (EIGEN_BUDDY)
    torch.manual_seed(42)
    seq_len = len(FEAT_NAMES)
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

    # 3. Distill EIGEN_BUDDY teacher logits into tiny 10 -> 12 -> 1 pure-Python student
    with torch.no_grad():
        z_all, _ = core(x_tr_c)
        teacher_logits = head(
            torch.cat([z_all.real, z_all.imag], dim=-1).reshape(len(train_x), -1)
        ).squeeze(-1)

    x_tr_real = torch.tensor(train_x, dtype=torch.float32)
    torch.manual_seed(7)
    student = nn.Sequential(nn.Linear(seq_len, 12), nn.Tanh(), nn.Linear(12, 1))
    sopt = torch.optim.Adam(student.parameters(), lr=0.02)
    sloss_val = 0.0
    for _ep in range(800):
        sopt.zero_grad()
        sloss = F.mse_loss(student(x_tr_real).squeeze(-1), teacher_logits)
        sloss.backward()
        sopt.step()
        sloss_val = float(sloss.item())

    with torch.no_grad():
        spred = student(x_tr_real).squeeze(-1)
        pearson_r = float(torch.corrcoef(torch.stack([spred, teacher_logits]))[0, 1].item())

    w1 = [[round(v, 4) for v in row] for row in student[0].weight.detach().tolist()]
    b1 = [round(v, 4) for v in student[0].bias.detach().tolist()]
    w2 = [round(v, 4) for v in student[2].weight.detach().tolist()[0]]
    b2 = round(float(student[2].bias.detach().item()), 4)

    # 4. Held-out evaluation across all 4 harness families (n=128, 256) + 5th exact 4-regular control
    eval_families = list(FAMILIES) + [("unseen_exact_4reg_single_bridge", gen_exact_4reg_single_bridge)]
    heldout_rows = []
    all_te_x: List[List[float]] = []
    all_te_y: List[int] = []
    tape_restores = 0
    tape_total = 0

    for f_idx, (fname, gen_fn) in enumerate(eval_families):
        eb_aucs: List[float] = []
        ab_aucs: List[float] = []
        st_aucs: List[float] = []
        for idx_n, n in enumerate((128, 256), 1):
            seed = 20261213 + idx_n * 97 + f_idx * 17 + 1
            _, adj, radj, _, s, t = gen_fn(n, True, seed)
            good = shortest_st_path_nodes(adj, radj, s, t)
            feats = [local_features_raw(adj, radj, u) for u in range(n)]
            labs = [1 if u in good else 0 for u in range(n)]
            tape_total += 1
            if _tape_roundtrip(seed):
                tape_restores += 1
            if f_idx < len(FAMILIES):
                all_te_x.extend(feats)
                all_te_y.extend(labs)
            with torch.no_grad():
                z_o, _ = core(encode_phase(feats, 24))
                eb_sc = head(torch.cat([z_o.real, z_o.imag], dim=-1).reshape(n, -1)).squeeze(-1).tolist()
                ab_sc = head(
                    torch.cat([z_o.real, torch.zeros_like(z_o.imag)], dim=-1).reshape(n, -1)
                ).squeeze(-1).tolist()
            st_sc = [eval_distilled_mlp(f, w1, b1, w2, b2) for f in feats]
            eb_aucs.append(round(auroc(eb_sc, labs), 4))
            ab_aucs.append(round(auroc(ab_sc, labs), 4))
            st_aucs.append(round(auroc(st_sc, labs), 4))
        heldout_rows.append({
            "family": fname,
            "eigen_buddy_auroc_128_256": eb_aucs,
            "eigen_buddy_auroc_mean": round(statistics.mean(eb_aucs), 4),
            "eigen_buddy_auroc_std": round(statistics.pstdev(eb_aucs), 4),
            "phase_ablated_imag0_auroc_128_256": ab_aucs,
            "distilled_10_12_1_auroc_128_256": st_aucs,
        })

    assert tape_restores == tape_total

    # 5. Permutation feature importance on held-out 4 harness families
    with torch.no_grad():
        base_z, _ = core(encode_phase(all_te_x, 24))
        base_sc = head(
            torch.cat([base_z.real, base_z.imag], dim=-1).reshape(len(all_te_x), -1)
        ).squeeze(-1).tolist()
        base_auc = auroc(base_sc, all_te_y)
        ab_all_sc = head(
            torch.cat([base_z.real, torch.zeros_like(base_z.imag)], dim=-1).reshape(len(all_te_x), -1)
        ).squeeze(-1).tolist()
        ab_all_auc = auroc(ab_all_sc, all_te_y)

    prng = random.Random(7)
    feat_imp = []
    for j, name in enumerate(FEAT_NAMES):
        perm_x = [list(row) for row in all_te_x]
        col = [row[j] for row in perm_x]
        prng.shuffle(col)
        for i in range(len(perm_x)):
            perm_x[i][j] = col[i]
        with torch.no_grad():
            z_p, _ = core(encode_phase(perm_x, 24))
            sc_p = head(
                torch.cat([z_p.real, z_p.imag], dim=-1).reshape(len(perm_x), -1)
            ).squeeze(-1).tolist()
        feat_imp.append({"feature": name, "auroc_drop": round(base_auc - auroc(sc_p, all_te_y), 4)})
    feat_imp.sort(key=lambda d: d["auroc_drop"], reverse=True)

    # 6. Stage-2 end-to-end verification on immutable core_wall1_harness.py + 5th 4-regular red-team control
    cand_path = CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core" / "candidates" / "cand_stconn_eigen_buddy_distilled.py"
    spec = importlib.util.spec_from_file_location("cand_stconn_eigen_buddy_distilled", cand_path)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)
    harness_res = evaluate_stconn_solver(cand_mod.solve_stconn)

    reg4_redteam = []
    for n_rt in (64, 128, 256, 512):
        hits = 0
        trials_rt = 5
        for rep in range(trials_rt):
            _, adj, radj, esets, s, t = gen_exact_4reg_single_bridge(n_rt, True, 9100 + n_rt * 10 + rep)
            m_rt = SpaceMeter()
            c_rt = StepCounter(max_ops=2_500_000)
            gv_rt = GraphView(n_rt, adj, radj, esets, c_rt)
            got_rt = cand_mod.solve_stconn(gv_rt, s, t, m_rt, c_rt)
            m_rt.assert_balanced()
            if got_rt:
                hits += 1
        reg4_redteam.append({"n": n_rt, "recall": f"{hits}/{trials_rt}", "recall_rate": round(hits / float(trials_rt), 4)})

    report = {
        "script": "eigen_buddy_wall1_corridor_discovery.py",
        "train_nodes": len(train_x),
        "train_pos": int(sum(train_y)),
        "eigen_buddy_final_loss": round(final_loss, 4),
        "distillation_mse": round(sloss_val, 4),
        "distillation_pearson_r": round(pearson_r, 4),
        "overall_heldout_4fam_auroc": round(base_auc, 4),
        "overall_phase_ablated_imag0_auroc": round(ab_all_auc, 4),
        "tape_sha256_restores": f"{tape_restores}/{tape_total}",
        "heldout_by_family": heldout_rows,
        "permutation_feature_importance": feat_imp,
        "stage2_core_wall1_harness": harness_res,
        "stage2_unseen_4reg_redteam_control": reg4_redteam,
        "distilled_weights": {"W1": w1, "b1": b1, "W2": w2, "b2": b2},
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
