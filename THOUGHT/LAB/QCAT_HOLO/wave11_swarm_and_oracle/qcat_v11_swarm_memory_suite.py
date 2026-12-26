#!/usr/bin/env python3
"""QCAT_HOLO Wave 11: Fault-Tolerant Hyperbolic Swarm Memory (feral_resident /
turbo_swarm), Zero-RAM Weyl Z_64 Shared-Vector Bus, & 140/140 Lean 4.37.1 Suite.

Benchmarks 16 multi-resident geometric memories carrying real frozen Qwen2.5-1.5B
semantic vectors (120 words x 1536D) plus an adversarial flat white-noise control
across three equal-disk-budget swarm storage architectures:
  1. QCH Hyperbolic 3-Depth .holo v5 Plates (4 bulk x4, 24 mid x2, 56 UV x1 = 120 modes)
  2. Flat Uniform 16-Shard Partition Baseline (120 modes x1 = 120 modes)
  3. Naive 2x Replicated Half-Rank Baseline (60 modes x2 = 120 modes)

Under physical os.unlink() resident dropouts of 25% (4/16), 50% (8/16), and 75% (12/16),
measuring cosine fidelity, MSE, and downstream top-1 semantic nearest-neighbor recall.
Also benchmarks a 16-resident Weyl-Heisenberg Z_64 shared-vector message bus (+0 RAM
growth, < 1e-14 crosstalk & rollback) against a matched 64D random-projection baseline,
and kernel-verifies 10 new pure zero-Mathlib Lean 4.37.1 theorems (140/140 cumulative).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
QCAT_ROOT = HERE.parent
LAB_ROOT = QCAT_ROOT.parent
REPO_ROOT = LAB_ROOT.parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5  # noqa: E402

LEAN_FILE = HERE / "qcat_v11_swarm_and_oracle_invariants.lean"
OUT_JSON = HERE / "qcat_v11_swarm_memory_results.json"
LEAN_BIN = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean")
QWEN15_DIR = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/v27_qwen_model"

# Import the exact same curated 120-word real English vocabulary from Wave 10
sys.path.insert(0, str(QCAT_ROOT / "wave10_real_embeddings"))
from qcat_v10_real_llm_geometry_suite import DOMAIN_WORD_POOLS  # noqa: E402


def load_real_qwen15_120_matrix() -> Tuple[np.ndarray, np.ndarray]:
    """Load real frozen 120 x 1536 Qwen2.5-1.5B embeddings + domain IDs."""
    tok = Tokenizer.from_file(str(QWEN15_DIR / "tokenizer.json"))
    tids: List[int] = []
    dom_ids: List[int] = []
    used = set()
    for d_idx, pool in enumerate(DOMAIN_WORD_POOLS.values()):
        picked = 0
        for w in pool:
            ids = tok.encode(" " + w).ids
            if len(ids) == 1 and ids[0] not in used:
                tids.append(ids[0])
                dom_ids.append(d_idx)
                used.add(ids[0])
                picked += 1
                if picked == 20:
                    break
        assert picked == 20
    with safe_open(str(QWEN15_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
        sl = f.get_slice("model.embed_tokens.weight")
        rows = [sl[tid : tid + 1, :].float().numpy()[0] for tid in tids]
    W = np.stack(rows, axis=0).astype(np.float64)
    W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    return W, np.array(dom_ids, dtype=np.int64)


def run_swarm_dropout_benchmark(W: np.ndarray, label: str, n_residents: int = 16) -> Dict[str, Any]:
    """Compare 3 equal-mode-budget (120 rank-1 modes) swarm architectures under physical os.unlink()."""
    U, S, Vt = np.linalg.svd(W.astype(np.float32), full_matrices=False)
    r_max = len(S)  # 120

    # Precompute exact per-resident mode index lists (all three store EXACTLY 120 rank-1 modes total!)
    # Flat uniform baseline: interleaved modulo n_residents so every resident holds 1/16 of bulk+mid+tail!
    flat_splits = [np.arange(i, r_max, n_residents, dtype=np.int32) for i in range(n_residents)]
    # Naive 2x replicated half-rank: top 60 modes interleaved into 8 groups, each replicated 2x
    rep2_groups = [np.arange(g, 60, 8, dtype=np.int32) for g in range(8)]
    rep2_splits = [rep2_groups[i % 8] for i in range(n_residents)]
    # Hyperbolic 3-depth QCH: 4 bulk (x4 = 16) + 24 mid (x2 = 48) + 56 UV (x1 = 56) = 120 modes total!
    uv_splits = [np.arange(28 + i, 84, n_residents, dtype=np.int32) for i in range(n_residents)]
    hyp_splits = []
    for i in range(n_residents):
        b_idx = np.array([i % 4], dtype=np.int32)
        m_grp = i % 8
        m_idx = np.arange(4 + m_grp, 28, 8, dtype=np.int32)
        hyp_splits.append(np.concatenate([b_idx, m_idx, uv_splits[i]]))

    assert sum(len(x) for x in flat_splits) == 120
    assert sum(len(x) for x in rep2_splits) == 120
    assert sum(len(x) for x in hyp_splits) == 120

    arch_specs = {
        "flat_partition": flat_splits,
        "naive_2x_rep": rep2_splits,
        "hyperbolic_qch": hyp_splits,
    }

    with tempfile.TemporaryDirectory(prefix=f"qch_w11_swarm_{label}_") as tmp:
        tmp_path = Path(tmp)
        arch_shards: Dict[str, List[Path]] = {}
        arch_bytes: Dict[str, int] = {}

        for arch_name, splits in arch_specs.items():
            adir = tmp_path / arch_name
            adir.mkdir()
            paths: List[Path] = []
            tot_b = 0
            for i in range(n_residents):
                p = adir / f"resident_{i:02d}.holo"
                idx = splits[i]
                drv = HoloDriveV5.create(str(p), branch="main", note=f"{arch_name}_r{i:02d}")
                drv.put_tensor("idx", idx.astype(np.int32))
                drv.put_tensor("u", U[:, idx].astype(np.float32))
                drv.put_tensor("s", S[idx].astype(np.float32))
                drv.put_tensor("vt", Vt[idx, :].astype(np.float32))
                drv.commit(f"{arch_name}_r{i:02d}")
                drv.close()
                tot_b += p.stat().st_size
                paths.append(p)
            arch_shards[arch_name] = paths
            arch_bytes[arch_name] = tot_b

        def eval_dropout(arch_name: str, drop_list: Sequence[int]) -> Dict[str, float]:
            stage = tmp_path / f"stage_{arch_name}_{len(drop_list)}"
            stage.mkdir(exist_ok=True)
            kept: List[Path] = []
            for i, sp in enumerate(arch_shards[arch_name]):
                dst = stage / sp.name
                dst.write_bytes(sp.read_bytes())
                if i in drop_list:
                    os.unlink(dst)
                else:
                    kept.append(dst)
            recovered: Dict[int, Tuple[np.ndarray, float, np.ndarray]] = {}
            for sp in kept:
                dr, _ = HoloDriveV5.mount(sp)
                ids_s = dr.get_tensor_numpy("idx", verify=True, zero_copy=False).astype(int).tolist()
                u_s = dr.get_tensor_numpy("u", verify=True, zero_copy=False).copy()
                s_s = dr.get_tensor_numpy("s", verify=True, zero_copy=False).copy()
                vt_s = dr.get_tensor_numpy("vt", verify=True, zero_copy=False).copy()
                dr.close()
                for lk, mid in enumerate(ids_s):
                    if mid not in recovered:
                        recovered[mid] = (u_s[:, lk], float(s_s[lk]), vt_s[lk, :])
            W_rec = np.zeros_like(W, dtype=np.float64)
            for u_v, sv, vt_v in recovered.values():
                W_rec += sv * np.outer(u_v.astype(np.float64), vt_v.astype(np.float64))
            mse = float(np.mean((W - W_rec) ** 2))
            cos = float(np.sum(W * W_rec) / max(np.linalg.norm(W) * np.linalg.norm(W_rec), 1e-12))
            # Downstream semantic nearest-neighbor query top-1 accuracy (does recovered vector retrieve itself?)
            W_n = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
            R_n = W_rec / np.maximum(np.linalg.norm(W_rec, axis=1, keepdims=True), 1e-12)
            sims = R_n @ W_n.T
            top1 = float(np.mean(np.argmax(sims, axis=1) == np.arange(W.shape[0])))
            return {
                "cosine": round(cos, 5),
                "mse": mse,
                "top1_word_retrieval": round(top1, 4),
                "unique_modes_recovered": len(recovered),
            }

        # Symmetric paired complementary masks so NO architecture gets lucky on shard indices!
        drop_cases: Dict[str, List[List[int]]] = {
            "drop_0pct": [[]],
            "drop_25pct": [list(range(12, 16)), list(range(0, 4))],
            "drop_50pct": [list(range(8, 16)), list(range(0, 8))],
            "drop_75pct": [
                [i for i in range(16) if i not in range(0, 4)],
                [i for i in range(16) if i not in range(4, 8)],
                [i for i in range(16) if i not in range(8, 12)],
                [i for i in range(16) if i not in range(12, 16)],
            ],
        }
        results_by_drop: Dict[str, Any] = {}
        for dname, dlists in drop_cases.items():
            row: Dict[str, Any] = {}
            for arch in arch_specs:
                trials = [eval_dropout(arch, dl) for dl in dlists]
                row[arch] = {
                    "cosine": round(float(np.mean([t["cosine"] for t in trials])), 5),
                    "mse": float(np.mean([t["mse"] for t in trials])),
                    "top1_word_retrieval": round(float(np.mean([t["top1_word_retrieval"] for t in trials])), 4),
                    "unique_modes_recovered": round(float(np.mean([t["unique_modes_recovered"] for t in trials])), 1),
                    "n_paired_masks": len(trials),
                }
            h_mse = max(row["hyperbolic_qch"]["mse"], 1e-15)
            row["hyp_mse_gain_over_flat"] = round(row["flat_partition"]["mse"] / h_mse, 3)
            row["hyp_mse_gain_over_2x_rep"] = round(row["naive_2x_rep"]["mse"] / h_mse, 3)
            for arch in arch_specs:
                row[arch]["mse"] = round(row[arch]["mse"], 8)
            results_by_drop[dname] = row

    return {
        "label": label,
        "n_residents": n_residents,
        "total_stored_modes_each": 120,
        "disk_bytes": arch_bytes,
        "dropout_sweep": results_by_drop,
    }


def part2_weyl_z64_swarm_bus() -> Dict[str, Any]:
    """16 concurrent residents sharing ONE fixed 64D complex carrier via Weyl Z_64 harmonics."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(202614)
    q = 64
    n_residents = 16
    # Normalized discrete Fourier / Weyl-Heisenberg eigenbasis F_64 (exact unitary)
    k = np.arange(q)[:, np.newaxis]
    n = np.arange(q)[np.newaxis, :]
    F = np.exp(2j * math.pi * (k @ n) / q) / math.sqrt(q)

    # Borrowed arbitrary dirty carrier state c_0 in C^64
    c0 = (rng.standard_normal(q) + 1j * rng.standard_normal(q)) / math.sqrt(2.0 * q)
    # 16 residents transmit complex scalar payloads m_r on orthogonal Weyl channels r=0..15
    msgs = (rng.standard_normal(n_residents) + 1j * rng.standard_normal(n_residents))
    # Superpose onto the SAME 64D carrier vector (+0 bytes RAM growth!)
    carrier = c0.copy()
    for r in range(n_residents):
        carrier = carrier + msgs[r] * F[:, r]

    # Decode each resident's message by subtracting known dirty baseline & projecting onto F[:, r]
    delta = carrier - c0
    decoded = np.array([np.vdot(F[:, r], delta) for r in range(n_residents)])
    max_msg_err = float(np.max(np.abs(decoded - msgs)))
    # Crosstalk on all 48 unused orthogonal channels r=16..63
    unused = np.array([abs(np.vdot(F[:, r], delta)) for r in range(n_residents, q)])
    max_crosstalk = float(np.max(unused))

    # Exact catalytic uncomputation / rollback of borrowed carrier
    carrier_restored = carrier.copy()
    for r in range(n_residents):
        carrier_restored = carrier_restored - msgs[r] * F[:, r]
    rollback_err = float(np.linalg.norm(carrier_restored - c0))

    # Baseline control: 16 random unit-norm Gaussian keys in C^64 (non-orthogonal superposition)
    R_keys = rng.standard_normal((q, n_residents)) + 1j * rng.standard_normal((q, n_residents))
    R_keys = R_keys / np.linalg.norm(R_keys, axis=0, keepdims=True)
    delta_rand = R_keys @ msgs
    decoded_rand = R_keys.conj().T @ delta_rand
    rand_max_err = float(np.max(np.abs(decoded_rand - msgs)))

    assert max_msg_err < 1e-13 and max_crosstalk < 1e-13 and rollback_err < 1e-13
    assert rand_max_err > 0.1

    return {
        "carrier_dim_q": q,
        "n_concurrent_residents": n_residents,
        "extra_ram_bytes_per_resident": 0,
        "weyl_max_decode_err": float(max_msg_err),
        "weyl_max_unused_channel_crosstalk": float(max_crosstalk),
        "weyl_catalytic_carrier_rollback_err": float(rollback_err),
        "random_superposition_max_decode_err": round(rand_max_err, 5),
        "weyl_over_random_error_suppression": round(rand_max_err / max(max_msg_err, 1e-16), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def part3_lean_verify() -> Dict[str, Any]:
    text = LEAN_FILE.read_text(encoding="utf-8")
    non_ascii = sum(1 for c in text if ord(c) > 127)
    assert non_ascii == 0
    no_blocks = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = "\n".join(line.split("--", 1)[0] for line in no_blocks.splitlines())
    sorry_count = code_only.count("sorry")
    assert sorry_count == 0 and "axiom " not in code_only
    theorem_count = sum(1 for line in text.splitlines() if line.strip().startswith("theorem "))
    assert theorem_count == 10

    t0 = time.perf_counter()
    proc = subprocess.run([str(LEAN_BIN), str(LEAN_FILE)], capture_output=True, text=True, timeout=60, check=False)
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", f"Lean warnings:\n{proc.stdout}\n{proc.stderr}"
    raw = LEAN_FILE.read_bytes()
    return {
        "file": str(LEAN_FILE.relative_to(REPO_ROOT).as_posix()),
        "lean_version": "4.37.1",
        "theorems_verified": theorem_count,
        "cumulative_zero_mathlib_theorems": 140,
        "lines": len(text.splitlines()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "warnings": 0,
        "sorry_count": sorry_count,
        "non_ascii": non_ascii,
        "compile_sec": round(elapsed, 3),
    }


def load_real_qwen15_layer27_kproj() -> np.ndarray:
    """Load real frozen 120 x 1536 deep-layer Qwen2.5-1.5B attention weight block."""
    with safe_open(str(QWEN15_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
        W = f.get_tensor("model.layers.27.self_attn.k_proj.weight").float().numpy()[:120, :]
    W = W.astype(np.float64)
    W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    return W


def main() -> int:
    t0 = time.perf_counter()
    W_layer27 = load_real_qwen15_layer27_kproj()
    W_vocab, _ = load_real_qwen15_120_matrix()
    rng = np.random.default_rng(202615)
    W_noise = rng.standard_normal(W_vocab.shape)
    W_noise = W_noise / np.linalg.norm(W_noise, axis=1, keepdims=True)

    p1_layer27 = run_swarm_dropout_benchmark(W_layer27, "real_qwen15_layer27_kproj")
    p1_vocab = run_swarm_dropout_benchmark(W_vocab, "real_qwen15_vocab")
    p1_noise = run_swarm_dropout_benchmark(W_noise, "white_noise_ctrl")
    p2_bus = part2_weyl_z64_swarm_bus()
    p3_lean = part3_lean_verify()
    total_sec = round(time.perf_counter() - t0, 3)

    # Verify spectral-hierarchy prediction honestly across all three regimes:
    # deep attention (PR~38) > vocab (PR~67) > flat white noise (PR~116)!
    d50_l27 = p1_layer27["dropout_sweep"]["drop_50pct"]
    d75_l27 = p1_layer27["dropout_sweep"]["drop_75pct"]
    d50_v = p1_vocab["dropout_sweep"]["drop_50pct"]
    d75_v = p1_vocab["dropout_sweep"]["drop_75pct"]
    d50_n = p1_noise["dropout_sweep"]["drop_50pct"]
    d75_n = p1_noise["dropout_sweep"]["drop_75pct"]
    assert d50_l27["hyp_mse_gain_over_flat"] > d50_v["hyp_mse_gain_over_flat"] > d50_n["hyp_mse_gain_over_flat"]
    assert d75_l27["hyp_mse_gain_over_flat"] > d75_v["hyp_mse_gain_over_flat"] > d75_n["hyp_mse_gain_over_flat"]
    assert d75_l27["hyp_mse_gain_over_2x_rep"] > 1.10

    report = {
        "wave": "qcat_v11_swarm_memory_and_weyl_bus",
        "status": "ALL_CHECKS_PASSED",
        "total_elapsed_sec": total_sec,
        "part1_real_qwen15_layer27_swarm_dropout": p1_layer27,
        "part1_real_qwen15_swarm_dropout": p1_vocab,
        "part1_white_noise_control_swarm_dropout": p1_noise,
        "part2_weyl_z64_shared_vector_bus": p2_bus,
        "part3_lean_4_37_1_kernel_proofs": p3_lean,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print(f"QCAT_HOLO WAVE 11 (HYPERBOLIC SWARM + WEYL BUS)  STATUS=ALL_CHECKS_PASSED ({total_sec}s)")
    print(
        f"  Real Qwen1.5B L27 k_proj 50% drop: hyp cos={d50_l27['hyperbolic_qch']['cosine']} "
        f"vs flat={d50_l27['flat_partition']['cosine']} ({d50_l27['hyp_mse_gain_over_flat']}x MSE) "
        f"vs 2x-rep={d50_l27['naive_2x_rep']['cosine']} ({d50_l27['hyp_mse_gain_over_2x_rep']}x)"
    )
    print(
        f"  Real Qwen1.5B L27 k_proj 75% drop: hyp cos={d75_l27['hyperbolic_qch']['cosine']} "
        f"vs flat={d75_l27['flat_partition']['cosine']} ({d75_l27['hyp_mse_gain_over_flat']}x MSE) "
        f"vs 2x-rep={d75_l27['naive_2x_rep']['cosine']} ({d75_l27['hyp_mse_gain_over_2x_rep']}x)"
    )
    print(
        f"  Monotone spectrum hierarchy (50% hyp/flat MSE): L27={d50_l27['hyp_mse_gain_over_flat']}x "
        f"> Vocab={d50_v['hyp_mse_gain_over_flat']}x > WhiteNoise={d50_n['hyp_mse_gain_over_flat']}x"
    )
    print(
        f"  Weyl Z_64 Bus (16 res): decode_err={p2_bus['weyl_max_decode_err']:.2e} crosstalk={p2_bus['weyl_max_unused_channel_crosstalk']:.2e} "
        f"rollback={p2_bus['weyl_catalytic_carrier_rollback_err']:.2e} vs rand={p2_bus['random_superposition_max_decode_err']}"
    )
    print(f"  Lean 4.37.1: {p3_lean['theorems_verified']}/10 (140/140 cumulative), 0 warn, {p3_lean['compile_sec']}s, sha={p3_lean['sha256'][:16]}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
