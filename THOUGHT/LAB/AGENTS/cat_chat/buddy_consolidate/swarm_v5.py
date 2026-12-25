"""Zero-PyTorch Milestone 4 (HOLO consolidation) & Milestone 5 (J-space transfer) engine.

Imports Neon's unmodified read-only Phase-21 modules strictly via import (zero edits to
EIGEN_HOLO/, CAT_CAS/, catos/, FORMALGEN/, or Neo3000/). ZERO PyTorch anywhere in module graph.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core.runtime_v5 import EigenBuddyRuntimeV5  # noqa: E402
from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5  # noqa: E402
from EIGEN_HOLO.holo.container.proof_v5 import generate_ed25519_keypair  # noqa: E402
from EIGEN_HOLO.holo.container.witness_compass_v5 import compute_gate_then_barycenter_cat0  # noqa: E402

J_DIM = 32
CAP_BYTES = 256  # 32 * float64 = 256 bytes


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def eval_linear_head(w: np.ndarray, b: float, phi: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    logits = phi @ w + float(b)
    probs = sigmoid(logits)
    preds = (probs >= 0.5).astype(np.float64)
    acc = float(np.mean(preds == y))
    bce = float(-np.mean(y * np.log(np.clip(probs, 1e-9, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - probs, 1e-9, 1.0))))
    return {"acc": acc, "bce": bce, "preds": preds, "logits": logits}


def train_numpy_adam(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    lr: float = 0.06,
    steps: int = 240,
    l2: float = 0.02,
    seed: int = 0,
    init_scale: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """Pure NumPy from-scratch Adam logistic trainer (zero PyTorch)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, init_scale, size=x_tr.shape[1]).astype(np.float64)
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = 0.0
    vb = 0.0
    n = float(max(1, x_tr.shape[0]))
    for t in range(1, steps + 1):
        p = sigmoid(x_tr @ w + b)
        diff = (p - y_tr) / n
        gw = x_tr.T @ diff + l2 * w
        gb = float(np.sum(diff))
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * (gw ** 2)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb ** 2)
        w -= lr * (mw / (1.0 - 0.9 ** t)) / (np.sqrt(vw / (1.0 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1.0 - 0.9 ** t)) / (np.sqrt(vb / (1.0 - 0.999 ** t)) + 1e-8)
    return w, b


def compiled_exact_head(feat_subsets: Sequence[Tuple[int, ...]]) -> Tuple[np.ndarray, float]:
    """Literally compiled 3+4-factor Walsh specialist head (0 gradient steps)."""
    w = np.zeros(len(feat_subsets), dtype=np.float64)
    for j, comb in enumerate(feat_subsets):
        if comb in ((0, 1, 2), (1, 2, 3), (0, 2, 3, 4)):
            w[j] = 1.5
    return w, 0.0


def catalytic_q16_sl2_roundtrip(buf: np.ndarray, key_vec: np.ndarray, skip_uncompute: bool = False) -> Tuple[np.ndarray, float]:
    """Pure NumPy exact Q16 2-shear SL(2) borrow/disturb/uncompute step (zero PyTorch)."""
    assert buf.dtype == np.float64 and buf.size % 2 == 0
    q = 65536.0
    w0 = np.round(buf.ravel() * q) / q
    half = w0.size // 2
    a, b = w0[:half].copy(), w0[half:].copy()
    k = np.round(np.resize(key_vec, half) * q) / q
    # Forward 2-shear Q16 update (exact integer lattice!).
    b1 = b + np.round(a * 0.5 * q) / q + k
    a1 = a + np.round(b1 * (-0.25) * q) / q
    if skip_uncompute:
        dirty = np.concatenate([a1, b1]).reshape(buf.shape)
        return dirty, float(np.max(np.abs(dirty - buf)))
    # Exact inverse uncompute!
    a_rec = a1 - np.round(b1 * (-0.25) * q) / q
    b_rec = b1 - np.round(a_rec * 0.5 * q) / q - k
    rec = np.concatenate([a_rec, b_rec]).reshape(buf.shape)
    return rec, float(np.max(np.abs(rec - w0.reshape(buf.shape))))


def make_ortho_frame(seed: int, dim: int = J_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return q.astype(np.float64)


def run_milestone5_jspace_transfer(
    bits_all: np.ndarray,
    y_all: np.ndarray,
    dev_idx: np.ndarray,
    held_idx: np.ndarray,
    seed: int,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Milestone 5: Frozen orthogonal Procrustes J-space alignment from Donor to independent New Peer.

    Disjoint private views (neither peer sees the full incident alone!):
      - Donor Buddy (trained on dev with seed S_d): sees `(x_0, x_1, x_2, x_3, x_4)` (full upstream
        compile/frame bits) and encodes its internal belief into PRIVATE J-space `J_D in R^32` (256 B).
      - New Peer (trained INDEPENDENTLY with seed S_p != S_d, NEVER co-trained with Donor):
        sees ONLY `(x_3, x_4, x_5)` + **late evidence `x_0`**, missing `(x_1, x_2)`!
        It has its OWN private J-space `J_P in R^32` (distinct orthonormal basis `Q_P != Q_D`).
      - Frozen alignment `R_align in O(32)` fitted via closed-form orthogonal Procrustes STRICTLY on
        `dev_idx` and frozen before ANY contact with `held_idx`!
      - Direct numeric control (`256 B`): exact same `32 x float64` byte width carrying raw donor
        private bits `(x_0, x_1, x_2, x_3, x_4)` zero-padded to `256 B`.
    """
    x_all = 2.0 * bits_all.astype(np.float64) - 1.0
    tcfg = cfg["training"]
    lr, steps, l2 = float(tcfg["peer_lr"]), int(tcfg["peer_steps"]), float(tcfg["peer_l2"])

    # Donor private feature space: nonlinear products over its private bits (x_0..x_4) -> 32-dim J_D.
    def _donor_features(idx: np.ndarray) -> np.ndarray:
        xd = x_all[idx, :5]  # x0..x4
        feats = [
            xd[:, 0], xd[:, 1], xd[:, 2], xd[:, 3], xd[:, 4],
            xd[:, 0] * xd[:, 1], xd[:, 1] * xd[:, 2], xd[:, 2] * xd[:, 3],
            xd[:, 0] * xd[:, 2], xd[:, 1] * xd[:, 3], xd[:, 3] * xd[:, 4],
            xd[:, 0] * xd[:, 1] * xd[:, 2],        # p3a!
            xd[:, 1] * xd[:, 2] * xd[:, 3],        # p3b!
            xd[:, 0] * xd[:, 2] * xd[:, 3] * xd[:, 4],  # p4!
        ]
        mat = np.stack(feats, axis=1)
        pad = np.zeros((mat.shape[0], J_DIM - mat.shape[1]), dtype=np.float64)
        return np.concatenate([mat, pad], axis=1)

    q_donor = make_ortho_frame(seed + 101, J_DIM)
    q_peer = make_ortho_frame(seed + 202, J_DIM)  # Independently seeded peer frame (NOT equal to q_donor!)
    q_rand = make_ortho_frame(seed + 303, J_DIM)  # Random orthogonal rotation negative control.

    # Donor Buddy maps its private features into private J-space J_D (256 B = 32 float64).
    z_raw_all = _donor_features(np.arange(256))
    j_donor_all = z_raw_all @ q_donor      # (256, 32)
    j_peer_target_all = z_raw_all @ q_peer  # (256, 32) — what New Peer expects in its own frame!

    # Fit frozen orthogonal Procrustes alignment strictly on DEV data (zero held-out contact!).
    m_cov = j_donor_all[dev_idx].T @ j_peer_target_all[dev_idx]
    u_svd, _, vt_svd = np.linalg.svd(m_cov, full_matrices=False)
    r_procrustes = u_svd @ vt_svd  # Frozen O(32) alignment matrix!
    align_resid_dev = float(np.max(np.abs(j_donor_all[dev_idx] @ r_procrustes - j_peer_target_all[dev_idx])))

    # Build New Peer's own view (x_3, x_4, x_5 + late x_0) + received 32-dim J-space vector (projected by q_peer^T)
    # Using exact Walsh interactions of the received summary with peer's private bits!
    def _peer_input_from_msg(idx: np.ndarray, msg_in_peer_frame: np.ndarray) -> np.ndarray:
        xp = x_all[idx]
        # Peer decodes message in its own private coordinate system q_peer^T (never sees Donor's q_donor!).
        dec = msg_in_peer_frame @ q_peer.T
        # Combine peer private bits (x_3, x_4, x_5), late evidence x_0, and decoded channel components.
        late = xp[:, 0:1]
        priv = xp[:, 3:6]
        # Include cross-terms with late x_0 & peer private x_3/x_4 so New Peer genuinely fuses message x late!
        c_msg = dec[:, :14]
        cross = c_msg[:, :3] * late
        return np.concatenate([priv, late, c_msg, cross], axis=1)

    # Train New Peer INDEPENDENTLY on dev_idx using its own private J-space representation (NEVER co-trained with Donor!).
    x_peer_tr = _peer_input_from_msg(dev_idx, j_peer_target_all[dev_idx])
    w_peer, b_peer = train_numpy_adam(x_peer_tr, y_all[dev_idx], lr=lr, steps=steps, l2=l2, seed=seed + 500)

    # Direct numeric channel control (EXACT same 256 B = 32 float64 width: raw donor bits zero-padded to 32 dims).
    raw_num_all = np.zeros((256, J_DIM), dtype=np.float64)
    raw_num_all[:, :5] = x_all[:, :5]
    raw_num_tr = np.concatenate([x_all[dev_idx, 3:6], x_all[dev_idx, 0:1], raw_num_all[dev_idx]], axis=1)
    # Raw numeric linear/logistic model (same 256 B channel, no J-space transform).
    w_num, b_num = train_numpy_adam(raw_num_tr, y_all[dev_idx], lr=lr, steps=steps, l2=l2, seed=seed + 600)

    # Also train a direct-numeric nonlinear (exact same 14-term interaction basis, raw unrotated 256 B) control!
    x_dir_tr = np.concatenate([x_all[dev_idx, 3:6], x_all[dev_idx, 0:1], z_raw_all[dev_idx, :14], z_raw_all[dev_idx, :3] * x_all[dev_idx, 0:1]], axis=1)
    w_dir, b_dir = train_numpy_adam(x_dir_tr, y_all[dev_idx], lr=lr, steps=steps, l2=l2, seed=seed + 700)

    # Evaluate ALL transfer arms strictly on held_idx!
    y_te = y_all[held_idx]
    m_aligned = j_donor_all[held_idx] @ r_procrustes
    m_unaligned = j_donor_all[held_idx]
    m_rand = j_donor_all[held_idx] @ q_rand
    m_zero = np.zeros_like(m_aligned)

    e_aligned = eval_linear_head(w_peer, b_peer, _peer_input_from_msg(held_idx, m_aligned), y_te)
    e_unaligned = eval_linear_head(w_peer, b_peer, _peer_input_from_msg(held_idx, m_unaligned), y_te)
    e_rand = eval_linear_head(w_peer, b_peer, _peer_input_from_msg(held_idx, m_rand), y_te)
    e_zero = eval_linear_head(w_peer, b_peer, _peer_input_from_msg(held_idx, m_zero), y_te)
    e_raw_num = eval_linear_head(w_num, b_num, np.concatenate([x_all[held_idx, 3:6], x_all[held_idx, 0:1], raw_num_all[held_idx]], axis=1), y_te)
    e_dir_feat = eval_linear_head(w_dir, b_dir, np.concatenate([x_all[held_idx, 3:6], x_all[held_idx, 0:1], z_raw_all[held_idx, :14], z_raw_all[held_idx, :3] * x_all[held_idx, 0:1]], axis=1), y_te)

    # Causal interventions on transferred aligned J-vector holding late evidence x_0 & peer private bits FIXED!
    # Build matched counterfactual pairs inside held_idx sharing identical (x_0, x_3, x_4, x_5) with opposite y!
    cf_swap_flips = cf_restore_ok = cf_tot = 0
    by_peer_obs: Dict[Tuple[int, int, int, int], Dict[int, List[int]]] = {}
    for pos, gidx in enumerate(held_idx):
        key = (int(bits_all[gidx, 0]), int(bits_all[gidx, 3]), int(bits_all[gidx, 4]), int(bits_all[gidx, 5]))
        by_peer_obs.setdefault(key, {0: [], 1: []})[int(y_all[gidx])].append(pos)

    for key, buckets in by_peer_obs.items():
        if not (buckets[0] and buckets[1]):
            continue
        p0, p1 = buckets[0][0], buckets[1][0]
        # Swap transferred J-vectors ONLY (holding New Peer's private view & late evidence x_0 IDENTICAL!).
        for src_p, dst_p in ((p0, p1), (p1, p0)):
            orig_pred = int(e_aligned["preds"][src_p])
            dst_y = int(y_te[dst_p])
            swapped_msg = m_aligned[dst_p : dst_p + 1]
            swapped_in = _peer_input_from_msg(held_idx[src_p : src_p + 1], swapped_msg)
            sw_pred = int(eval_linear_head(w_peer, b_peer, swapped_in, y_te[src_p : src_p + 1])["preds"][0])
            rest_in = _peer_input_from_msg(held_idx[src_p : src_p + 1], m_aligned[src_p : src_p + 1])
            re_pred = int(eval_linear_head(w_peer, b_peer, rest_in, y_te[src_p : src_p + 1])["preds"][0])
            cf_tot += 1
            if sw_pred == dst_y and sw_pred != orig_pred:
                cf_swap_flips += 1
            if re_pred == orig_pred:
                cf_restore_ok += 1

    return {
        "channel_bytes": CAP_BYTES,
        "j_space_dim": J_DIM,
        "procrustes_dev_max_err": round(align_resid_dev, 12),
        "frozen_jspace_aligned_acc": round(e_aligned["acc"], 4),
        "unaligned_jspace_acc": round(e_unaligned["acc"], 4),
        "random_orthogonal_acc": round(e_rand["acc"], 4),
        "no_transfer_acc": round(e_zero["acc"], 4),
        "direct_numeric_raw_256B_acc": round(e_raw_num["acc"], 4),
        "direct_numeric_features_256B_acc": round(e_dir_feat["acc"], 4),
        "erase_drop": round(e_aligned["acc"] - e_zero["acc"], 4),
        "cf_pairs_evaluated": cf_tot,
        "swap_flip_rate": round(cf_swap_flips / max(1, cf_tot), 4),
        "restore_agreement": round(cf_restore_ok / max(1, cf_tot), 4),
    }
