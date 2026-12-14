#!/usr/bin/env python3
"""Lever 4 (Fleet Blind-Spot Strike): Live EIGEN_BUDDY (NativeEigenCoreV2) Diagnostic on
Unstructured Wall-1 & Open C-Wall 3 + DIRECTION_LOCK.md / QEMU Phase-Tape Readiness Audit.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: EIGEN_BUDDY_boundary_audit_and_DIRECTION_LOCK_qemu_phase_tape_readiness
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic evaluation of NativeEigenCoreV2 on Wall-1/Wall-3 + QEMU asset inventory
CONSTRUCTION INPUTS:
  - Part 1 (Wall-1 EIGEN_BUDDY Boundary):
    Trains NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True) on small structured
    core_wall1_harness graphs (n=64) using the 10 blind O(deg) local observables, then tests
    cold on (a) double_broom control, (b) famE_uniform_2reg_torus_shear (100% uniform 2-in/2-out),
    (c) famG_zero_defect_savitch_3dag, and (d) famI_wide_savitch_3dag_L16_W128 (the real wall
    that killed both Wall-1 Gen-6 solvers!).
  - Part 2 (C-Wall 3 EIGEN_BUDDY Bridge Test):
    Tests whether NativeEigenCoreV2 can score raw algebraic descriptors of m=4, s=11 shift
    quadruples to separate low-obstruction (I4-free / low-kill) candidates from heavily
    obstructed ones on a strictly held-out test split, with complex phase ablation (imag=0).
  - Part 3 (DIRECTION_LOCK.md & QEMU Phase-Tape Ground-Truth Audit):
    Checks live qemu-system-x86_64 binary, PHASE_QEMU_REGISTRY.json (v0..v14), E182 file
    existence, and V28 QEMU results to ground a clean Go vs. Park decision for Raul.
VERIFICATION INPUTS:
  - Held-out AUROC, zero-variance mathematical blindness check on uniform regular graphs,
    phase ablation (imag=0) delta, SHA-256 catalytic tape roundtrips, and QEMU registry check.
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_and_qemu_readiness_audit.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import subprocess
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
KNOW_BRIDGE = CAT_CAS / "active" / "birth_of_a_compass" / "neon_compass_aids" / "knowability_bridge"
OUT_JSON = HERE / "eigen_buddy_and_qemu_readiness_audit_results.json"

sys.path.insert(0, str(LAB))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(KNOW_BRIDGE))
sys.path.insert(0, str(CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"))

from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402
from core_wall1_harness import FAMILIES  # noqa: E402
from eigen_buddy_wall1_corridor_discovery import (  # noqa: E402
    FEAT_NAMES,
    _tape_roundtrip,
    auroc,
    encode_phase,
    local_features_raw,
    shortest_st_path_nodes,
)
import wall1_unstructured_torture_suite as w1t  # noqa: E402
import compass_autonomous_wall3_loop as cal  # noqa: E402


def part1_eigen_buddy_wall1_boundary() -> Dict[str, Any]:
    """Train NativeEigenCoreV2 on structured n=64 graphs; audit cold on unstructured Wall-1 graphs."""
    train_x: List[List[float]] = []
    train_y: List[float] = []
    for fname, gen_fn in FAMILIES:
        for rep in range(3):
            n, adj, radj, _, s, t = gen_fn(64, True, 70000 + rep * 17)
            good = shortest_st_path_nodes(adj, radj, s, t)
            for u in range(n):
                train_x.append(local_features_raw(adj, radj, u))
                train_y.append(1.0 if u in good else 0.0)

    torch.manual_seed(42)
    seq_len = len(FEAT_NAMES)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(seq_len * 48, 64), nn.GELU(), nn.Linear(64, 1))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.004)
    x_tr_c = encode_phase(train_x, 24)
    y_tr = torch.tensor(train_y, dtype=torch.float32)
    pos_w = torch.tensor([(len(train_y) - sum(train_y)) / max(1.0, sum(train_y))])
    gen = torch.Generator().manual_seed(99)

    final_loss = 0.0
    for _ep in range(45):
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

    def eval_graph(n: int, adj, radj, s: int, t: int, internal_only: bool = False) -> Dict[str, Any]:
        good = shortest_st_path_nodes(adj, radj, s, t)
        feats = []
        labels = []
        for u in range(n):
            if internal_only and (len(adj[u]) != 3 or len(radj[u]) != 3):
                continue
            feats.append(local_features_raw(adj, radj, u))
            labels.append(1 if u in good else 0)
        distinct_vecs = len({tuple(round(v, 6) for v in f) for f in feats})
        with torch.no_grad():
            xc = encode_phase(feats, 24)
            z_o, _ = core(xc)
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(len(feats), -1)
            scores = head(ft).squeeze(-1).tolist()
        return dict(
            n_scored=len(feats),
            n_corridor=sum(labels),
            distinct_local_feature_vectors=distinct_vecs,
            auroc=round(auroc(scores, labels), 4),
        )

    broom_fn = dict(FAMILIES)["double_broom_sink_source_trap"]
    nb, ab, rb, _, sb, tb = broom_fn(128, True, 99101)
    ne, ae, re_, _, se, te = w1t.gen_uniform_2reg_torus_shear(32, True, 99102)
    ng, ag, rg, _, sg, tg = w1t.gen_zero_defect_savitch_3dag(24, 32, True, 99103)
    ni, ai, ri, _, si, ti = w1t.gen_zero_defect_savitch_3dag(16, 128, True, 99104)

    tapes_ok = sum(int(_tape_roundtrip(700 + i)) for i in range(4))
    assert tapes_ok == 4

    return dict(
        train_final_loss=round(final_loss, 4),
        catalytic_tape_roundtrips=f"{tapes_ok}/4",
        control_double_broom_n128=eval_graph(nb, ab, rb, sb, tb, internal_only=False),
        famE_uniform_2reg_torus_n1024=eval_graph(ne, ae, re_, se, te, internal_only=False),
        famG_savitch_3dag_L24_internal_only=eval_graph(ng, ag, rg, sg, tg, internal_only=True),
        famI_wide_savitch_3dag_L16_W128_internal_only=eval_graph(ni, ai, ri, si, ti, internal_only=True),
    )


def part2_eigen_buddy_on_wall3_m4_s11() -> Dict[str, Any]:
    """Test whether NativeEigenCoreV2 can guide Compass on REAL open C-Wall 3 (m=4, s=11)!

    Task: given raw cheap algebraic descriptors of an I3-valid (A_1, A_2, A_3, A_4) quadruple
    at m=4, s=11 (zero triple/quad-kill leakage!), predict whether the quadruple is I4-free
    (zero triple kills across all 5 gauges) vs obstructed. Held-out test + phase ablation.
    """
    A1 = [1, 2, 4, 8]
    A2 = [16, 32, 64, 128]
    rng = random.Random(20261944)

    def extract_wall3_feats(A3: List[int], A4: List[int]) -> List[float]:
        # 12 strictly O(1) cheap structural observables (NO triple-kill or quad-kill computation!)
        ex3 = [(c >> 8) & 7 for c in A3]
        ex4 = [(c >> 8) & 7 for c in A4]
        lo3 = [c & 0xF for c in A3]
        hi3 = [(c >> 4) & 0xF for c in A3]
        lo4 = [c & 0xF for c in A4]
        hi4 = [(c >> 4) & 0xF for c in A4]
        xor34 = [a ^ b for a, b in zip(A3, A4)]
        ex_xor = [(c >> 8) & 7 for c in xor34]
        # Alignment with A1^A2 diagonal: count columns where lo == hi
        diag3 = sum(1 for a, b in zip(lo3, hi3) if a == b)
        diag4 = sum(1 for a, b in zip(lo4, hi4) if a == b)
        # Overlap between extra-bit zero positions
        z3 = sum(1 for e in ex3 if e == 0)
        z4 = sum(1 for e in ex4 if e == 0)
        return [
            cal.rank_cols(lo3) / 4.0,
            cal.rank_cols(hi3) / 4.0,
            cal.rank_cols(lo4) / 4.0,
            cal.rank_cols(hi4) / 4.0,
            cal.rank_cols(ex3) / 3.0,
            cal.rank_cols(ex4) / 3.0,
            cal.rank_cols(ex_xor) / 3.0,
            cal.rank_cols([a ^ b for a, b in zip(lo3, hi3)]) / 4.0,
            cal.rank_cols([a ^ b for a, b in zip(lo4, hi4)]) / 4.0,
            diag3 / 4.0,
            diag4 / 4.0,
            (z3 + z4) / 8.0,
        ]

    # Build a balanced corpus of 120 I4-free (pos) + 120 I3-valid-but-triple-killed (neg) at s=11
    # strictly from the natural 1D-intersection pool!
    pos_x: List[List[float]] = []
    neg_x: List[List[float]] = []
    draws = 0
    while (len(pos_x) < 100 or len(neg_x) < 100) and draws < 40000:
        draws += 1
        A3 = [1 ^ 16, rng.randrange(256) | (1 << 8), rng.randrange(256) | (1 << 9), rng.randrange(256) | (1 << 10)]
        while True:
            m3 = [rng.randrange(1, 8) for _ in range(3)]
            if cal.rank_cols(m3) == 3:
                break
        A4 = [rng.randrange(256) | (m3[0] << 8), 2 ^ 32, rng.randrange(256) | (m3[1] << 8), rng.randrange(256) | (m3[2] << 8)]
        As = [A1, A2, A3, A4]
        if not cal.inv_gauge_pair_disjoint(As, 4):
            continue
        is_i4 = cal.find_gauge_triple_kill(As, 4) is None
        feat = extract_wall3_feats(A3, A4)
        if is_i4 and len(pos_x) < 100:
            pos_x.append(feat)
        elif (not is_i4) and len(neg_x) < 100:
            neg_x.append(feat)

    # Disjoint 70/30 train/test split
    tr_x = pos_x[:70] + neg_x[:70]
    tr_y = [1.0] * 70 + [0.0] * 70
    te_x = pos_x[70:] + neg_x[70:]
    te_y = [1] * len(pos_x[70:]) + [0] * len(neg_x[70:])

    torch.manual_seed(108)
    seq_len = len(tr_x[0])
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(seq_len * 48, 64), nn.GELU(), nn.Linear(64, 1))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.004)
    xc_tr = encode_phase(tr_x, 24)
    yt = torch.tensor(tr_y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(77)

    for _ep in range(55):
        perm = torch.randperm(len(tr_x), generator=gen)
        for st in range(0, len(tr_x), 32):
            bi = perm[st : st + 32]
            opt.zero_grad()
            z_o, _ = core(xc_tr[bi])
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(bi.shape[0], -1)
            loss = F.binary_cross_entropy_with_logits(head(ft).squeeze(-1), yt[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()

    with torch.no_grad():
        xc_te = encode_phase(te_x, 24)
        z_te, _ = core(xc_te)
        sc_full = head(torch.cat([z_te.real, z_te.imag], dim=-1).reshape(len(te_x), -1)).squeeze(-1).tolist()
        # Phase ablation (zero imaginary component!)
        z_ab = torch.complex(z_te.real, torch.zeros_like(z_te.imag))
        sc_imag0 = head(torch.cat([z_ab.real, z_ab.imag], dim=-1).reshape(len(te_x), -1)).squeeze(-1).tolist()

    return dict(
        corpus_draws=draws,
        n_train=len(tr_x),
        n_test=len(te_x),
        held_out_auroc=round(auroc(sc_full, te_y), 4),
        phase_ablation_imag0_auroc=round(auroc(sc_imag0, te_y), 4),
    )


def part3_qemu_and_direction_lock_audit() -> Dict[str, Any]:
    """Ground-truth inventory of QEMU binary, PHASE_QEMU_REGISTRY, E182, and V28 results."""
    qemu_bin = shutil.which("qemu-system-x86_64")
    qemu_ver = ""
    if qemu_bin:
        res = subprocess.run([qemu_bin, "--version"], capture_output=True, text=True, check=False)
        qemu_ver = res.stdout.splitlines()[0] if res.stdout else ""

    reg_path = CAT_CAS / "primitives" / "p03_qemu_phase_devices" / "PHASE_QEMU_REGISTRY.json"
    reg = json.loads(reg_path.read_text(encoding="ascii"))
    compiled = [d["version"] for d in reg["devices"] if d["role"] == "COMPILED_DEVICE"]
    retired = [d["version"] for d in reg["devices"] if d["role"] == "ARCHIVED_SUPERSEDED"]
    e182_exists = (CAT_CAS / "experiments" / "E182_qemu_phase_tape.py").exists()

    v28_path = CAT_CAS / "2_substrate_expansion" / "07_quantum_simulator" / "v28_qemu" / "exp_v28_qemu_results.json"
    v28_summary: Dict[str, Any] = {}
    if v28_path.exists():
        v28 = json.loads(v28_path.read_text(encoding="ascii"))
        v28_summary = dict(keys=list(v28.keys())[:8])
        if "cross_kerr" in v28:
            v28_summary["cross_kerr_abelian"] = v28["cross_kerr"].get("abelian")

    return dict(
        qemu_system_x86_64_path=qemu_bin,
        qemu_version=qemu_ver,
        registry_total_devices=len(reg["devices"]),
        compiled_device_versions=compiled,
        highest_compiled_milestone=reg["highest_compiled_milestone"],
        retired_versions=retired,
        direction_lock_e182_exists=e182_exists,
        v28_qemu_audit_summary=v28_summary,
        eigen_holo_last_active_commit="12af137b7 (Wave 6)",
    )


def main() -> None:
    t0 = time.perf_counter()
    p1 = part1_eigen_buddy_wall1_boundary()
    p2 = part2_eigen_buddy_on_wall3_m4_s11()
    p3 = part3_qemu_and_direction_lock_audit()

    out = dict(
        part1_eigen_buddy_wall1_boundary=p1,
        part2_eigen_buddy_on_wall3_m4_s11=p2,
        part3_qemu_and_direction_lock_audit=p3,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")

    print("=== PART 1: EIGEN_BUDDY (NativeEigenCoreV2) ON UNSTRUCTURED WALL-1 ===")
    print(f"  control double_broom (n=128):            AUROC={p1['control_double_broom_n128']['auroc']} (distinct_feats={p1['control_double_broom_n128']['distinct_local_feature_vectors']})")
    print(f"  famE uniform 2-reg torus (n=1024):       AUROC={p1['famE_uniform_2reg_torus_n1024']['auroc']} (distinct_feats={p1['famE_uniform_2reg_torus_n1024']['distinct_local_feature_vectors']})")
    print(f"  famG zero-defect Savitch L24 (internal): AUROC={p1['famG_savitch_3dag_L24_internal_only']['auroc']} (distinct_feats={p1['famG_savitch_3dag_L24_internal_only']['distinct_local_feature_vectors']})")
    print(f"  famI wide Savitch L16 W128 (internal):   AUROC={p1['famI_wide_savitch_3dag_L16_W128_internal_only']['auroc']} (distinct_feats={p1['famI_wide_savitch_3dag_L16_W128_internal_only']['distinct_local_feature_vectors']})")
    print("=== PART 2: EIGEN_BUDDY ON REAL OPEN C-WALL 3 (m=4, s=11 I4-FREE SCREENING) ===")
    print(f"  held-out AUROC={p2['held_out_auroc']} (imag=0 ablation={p2['phase_ablation_imag0_auroc']}, n_test={p2['n_test']}, draws={p2['corpus_draws']})")
    print("=== PART 3: QEMU & DIRECTION_LOCK.md AUDIT ===")
    print(f"  QEMU: {p3['qemu_version']} | highest_compiled={p3['highest_compiled_milestone']} | retired={p3['retired_versions']} | E182_exists={p3['direction_lock_e182_exists']}")
    print(f"DONE in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
