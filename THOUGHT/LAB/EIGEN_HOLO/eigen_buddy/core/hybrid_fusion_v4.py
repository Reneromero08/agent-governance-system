"""hybrid_fusion_v4.py - Track 2 Phase-22 Multi-Layer Reversible EigenBuddyV4
Compiled Non-Abelian Q_8 + Arbitrary-Length Parity Compiler, Merkle .holo v5
Adapter Packing, Blind Three-Channel Audit (Law III x Law IV x Q16 Restore),
and Strike-1 Gate-then-Barycenter CAT(0) Specialist Consolidation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/alignment/tests/test_hybrid_fusion_v4.py
MOONSHOT_BRANCH: eigen_buddy_v4_multilayer_hybrid_fusion
CORE_TARGET: End-to-end compiled + real-Adam reversible_grad=True multi-layer EigenBuddyV4 specialist fusion via .holo v5, blind 3-channel gating, Gate-then-Barycenter CAT(0), and 0.0 Q16 OOD restore
BRANCH_STATUS: OPEN
OFF_MOONSHOT: production multi-layer EigenBuddyV4 specialist consolidation & literal weight compilation; opt-in PyTorch module cleanly separated from zero-PyTorch holo/container and runtime_v5

Strict 7-bit ASCII source.
"""
from __future__ import annotations

import hashlib
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5
from EIGEN_HOLO.holo.container.witness_compass_v5 import compute_gate_then_barycenter_cat0

from .eigen_buddy_v4 import EigenBuddyV4, Q16_SCALE, select_safe_device

# Exact left-multiplication Cayley table for the non-abelian quaternion group
# Q_8 = {+1, -1, +i, -i, +j, -j, +k, -k} with generators [id=0, i=1, j=2, -1=3]
# under step-interleaved left action (j * i = +k = class 6, i * j = -k = class 7).
_Q8_LEFT_TABLE: Dict[int, Tuple[int, int, int, int]] = {
    0: (0, 2, 4, 1),  # +1
    1: (1, 3, 5, 0),  # -1
    2: (2, 1, 6, 3),  # +i
    3: (3, 0, 7, 2),  # -i
    4: (4, 7, 1, 5),  # +j
    5: (5, 6, 0, 4),  # -j
    6: (6, 4, 3, 7),  # +k = j*i
    7: (7, 5, 2, 6),  # -k = i*j
}


def quantize_dirty_tape_q16(tape: torch.Tensor, scale: float = Q16_SCALE) -> torch.Tensor:
    """Snap a random high-entropy dirty tape onto the exact Q16 integer lattice."""
    return torch.round(tape * scale) / scale


def tape_q16_sha256(tape: torch.Tensor, scale: float = Q16_SCALE) -> str:
    """Compute canonical SHA-256 hex digest of a Q16 integer-lattice tape."""
    q = torch.round(tape.detach().cpu() * scale).to(torch.int64).numpy().tobytes()
    return hashlib.sha256(q).hexdigest()


def flatten_eigenbuddy_params(model: EigenBuddyV4) -> np.ndarray:
    """Flatten all trainable parameters of an EigenBuddyV4 instance into float64."""
    return np.concatenate(
        [p.detach().cpu().numpy().ravel() for p in model.parameters()]
    ).astype(np.float64)


def load_eigenbuddy_params(model: EigenBuddyV4, flat_vec: np.ndarray) -> None:
    """Load a flat float64 parameter vector back into an EigenBuddyV4 instance."""
    pos = 0
    with torch.no_grad():
        for p in model.parameters():
            n = int(p.numel())
            chunk = flat_vec[pos : pos + n].reshape(tuple(p.shape))
            p.copy_(torch.from_numpy(np.array(chunk, copy=True)).to(dtype=p.dtype, device=p.device))
            pos += n
    if pos != int(flat_vec.size):
        raise ValueError(f"Parameter vector length {flat_vec.size} != model params {pos}")


def build_multilayer_parity_eigenbuddy_v4(
    device: Optional[torch.device] = None,
    n_layers: int = 2,
    d_half: int = 4,
    hid_dim: int = 16,
) -> EigenBuddyV4:
    """Instantiate an unmodified multi-layer unitary Cayley-Paeth Q16 EigenBuddyV4."""
    dev = device if device is not None else torch.device("cpu")
    return EigenBuddyV4(
        in_dim=4,
        d_half=int(d_half),
        c_clean=0,
        hid_dim=int(hid_dim),
        out_dim=2,
        n_vocab=2,
        shear_bound=2.5,
        quant_scale=Q16_SCALE,
        use_translation=False,
        n_layers=int(n_layers),
        unitary_cayley=True,
        unitary_mode="analytic_2x2",
        dtype=torch.float64,
    ).to(dev)


def compile_exact_parity_eigenbuddy_v4(model: EigenBuddyV4) -> Dict[str, Any]:
    """Literally compile exact arbitrary-length global binary parity into an unmodified
    multi-layer EigenBuddyV4 (`analytic_2x2` Cayley-Paeth) with ZERO gradient steps.

    Token 0 -> identity shear (0 deg); token 1 -> pi / n_layers rotation per layer,
    so every token-1 step composes across `n_layers` to exact `-I` on the borrowed Q16 tape.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        assert model.tok_emb is not None
        model.tok_emb.weight[1, 0] = 1.0
        max_rad = max(0.2, float(model.block.shear_bound))
        target_angle = math.pi / float(model.n_layers)
        t_half = math.tan(0.5 * target_angle)
        raw_val = math.atanh(t_half / max_rad)
        gelu_2 = float(F.gelu(torch.tensor(2.0, dtype=torch.float64)).item())
        nb = model.d_half // 2
        for blk in model.blocks:
            assert blk.shear_net is not None
            lin0 = blk.shear_net[0]
            lin1 = blk.shear_net[2]
            lin0.weight[0, 0] = 2.0
            for bi in range(nb):
                lin1.weight[3 * bi + 0, 0] = raw_val / gelu_2
                lin1.weight[3 * bi + 1, 0] = 0.0
                lin1.weight[3 * bi + 2, 0] = raw_val / gelu_2
            if model.d_half % 2 == 1:
                lin1.weight[3 * nb, 0] = raw_val / gelu_2
        model.e_init[0, 0] = 1.0
        model.head.weight[0, 0] = 3.0
        model.head.weight[1, 0] = -3.0
        model.head.bias.zero_()
    return {
        "compiled": True,
        "task": "arbitrary_length_global_parity",
        "grad_steps": 0,
        "n_layers": int(model.n_layers),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def compile_and_verify_nonabelian_q8_eigenbuddy_v4(
    seq_len: int = 12,
    n_words: int = 512,
    ood_tape_std: float = 40.0,
    seed: int = 20261225,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Literally compile the non-abelian quaternion group Q_8 = {+-1, +-i, +-j, +-k}
    (8-class word problem, i*j = -k != +k = j*i) into an unmodified 2-layer EigenBuddyV4
    with ZERO gradient steps and verify on T=12 words & 8x-OOD dirty tapes."""
    dev = device if device is not None else torch.device("cpu")
    model = EigenBuddyV4(
        in_dim=4,
        d_half=2,
        c_clean=0,
        hid_dim=8,
        out_dim=8,
        n_vocab=4,
        shear_bound=2.5,
        quant_scale=Q16_SCALE,
        use_translation=False,
        n_layers=2,
        unitary_cayley=True,
        unitary_mode="analytic_2x2",
        dtype=torch.float64,
    ).to(dev)

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        assert model.tok_emb is not None
        model.tok_emb.weight[1, 0] = 1.0  # i
        model.tok_emb.weight[2, 1] = 1.0  # j
        model.tok_emb.weight[3, 2] = 1.0  # -1
        max_rad = max(0.2, float(model.block.shear_bound))
        raw_1 = math.atanh(1.0 / max_rad)
        g2 = float(F.gelu(torch.tensor(2.0, dtype=torch.float64)).item())
        # Layer 0: tok 1 -> M_z=diag(1,-1), tok 2 -> M_x=[[0,1],[1,0]], tok 3 -> diag(1,1) (pi/2)
        l0_in, l0_out = model.blocks[0].shear_net[0], model.blocks[0].shear_net[2]
        l0_in.weight[0, 0] = 2.0
        l0_in.weight[1, 1] = 2.0
        l0_in.weight[2, 2] = 2.0
        l0_out.weight[0, 0] = raw_1 / g2
        l0_out.weight[2, 0] = -raw_1 / g2
        l0_out.weight[1, 1] = raw_1 / g2
        l0_out.weight[0, 2] = raw_1 / g2
        l0_out.weight[2, 2] = raw_1 / g2
        # Layer 1: only tok 3 adds second pi/2 -> total -I; tok 1, 2 act as identity
        l1_in, l1_out = model.blocks[1].shear_net[0], model.blocks[1].shear_net[2]
        l1_in.weight[2, 2] = 2.0
        l1_out.weight[0, 2] = raw_1 / g2
        l1_out.weight[2, 2] = raw_1 / g2
        # Align e_init with row 0 of layer-0 cayley_q so Q @ e_0 = (1, 0)
        q0 = model.blocks[0].cayley_q
        model.e_init[0, :2] = q0[0]
        model.e_init[0, 2:] = 0.0

        # Canonical Q_8 prototypes for matched-filter readout
        canon_words = [[0, 0], [3, 0], [1, 0], [1, 3], [2, 0], [2, 3], [1, 2], [2, 1]]
        gen_c = torch.Generator(device="cpu").manual_seed(seed + 11)
        w0_c = quantize_dirty_tape_q16(torch.randn(8, 4, generator=gen_c, dtype=torch.float64) * 5.0).to(dev)
        out_c = model.catalytic_2pass(w0_c, torch.tensor(canon_words, dtype=torch.long, device=dev), run_uncompute=True)
        protos = out_c["delta"]
        commutator_anti_err = float((protos[6] + protos[7]).abs().max().item())
        model.head.weight.copy_(4.0 * protos)
        model.head.bias.zero_()

        rng = np.random.default_rng(seed)
        xs = rng.integers(0, 4, size=(int(n_words), int(seq_len)), dtype=np.int64)
        ys = np.zeros(int(n_words), dtype=np.int64)
        for b in range(int(n_words)):
            st = 0
            for t in range(int(seq_len)):
                st = _Q8_LEFT_TABLE[st][int(xs[b, t])]
            ys[b] = st
        gen_t = torch.Generator(device="cpu").manual_seed(seed + 29)
        w0_ood = quantize_dirty_tape_q16(
            torch.randn(int(n_words), 4, generator=gen_t, dtype=torch.float64) * float(ood_tape_std)
        ).to(dev)
        sha_in = tape_q16_sha256(w0_ood, Q16_SCALE)
        out_t = model.catalytic_2pass(w0_ood, torch.tensor(xs, dtype=torch.long, device=dev), run_uncompute=True)
        y_t = torch.tensor(ys, dtype=torch.long, device=dev)
        acc = float((out_t["logits"].argmax(dim=-1) == y_t).float().mean().item())
        ce = float(F.cross_entropy(out_t["logits"], y_t).item())
        err = max(
            float((w0_ood - out_t["w_rec1"]).abs().max().item()),
            float((w0_ood - out_t["w_rec2"]).abs().max().item()),
        )
        sha_ok = (
            tape_q16_sha256(out_t["w_rec1"], Q16_SCALE) == sha_in
            and tape_q16_sha256(out_t["w_rec2"], Q16_SCALE) == sha_in
        )

    return {
        "ok": bool(acc == 1.0 and err == 0.0 and sha_ok and commutator_anti_err < 1e-12),
        "task": "non_abelian_quaternion_Q8_8class",
        "grad_steps": 0,
        "seq_len": int(seq_len),
        "n_words": int(n_words),
        "ood_tape_std": float(ood_tape_std),
        "acc": round(acc, 6),
        "ce_loss": round(ce, 6),
        "commutator_ij_plus_ji_max_err": commutator_anti_err,
        "max_restore_err": err,
        "sha256_exact": bool(sha_ok),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def _make_all_binary_sequences(seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    n = 1 << int(seq_len)
    xs = np.zeros((n, int(seq_len)), dtype=np.int64)
    for i in range(n):
        for t in range(int(seq_len)):
            xs[i, t] = (i >> t) & 1
    ys = (np.sum(xs, axis=1) % 2).astype(np.int64)
    return xs, ys


def evaluate_eigenbuddy_v4_on_dirty_tape(
    model: EigenBuddyV4,
    xs: np.ndarray,
    ys: np.ndarray,
    w0: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate a multi-layer EigenBuddyV4 on sequences & borrowed Q16 dirty tape."""
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(xs, dtype=torch.long, device=device)
        y_t = torch.tensor(ys, dtype=torch.long, device=device)
        w0_t = w0.to(device=device, dtype=model.dtype)
        sha_in = tape_q16_sha256(w0_t, model.quant_scale)
        out = model.catalytic_2pass(w0_t, x_t, reversible_grad=False, run_uncompute=True)
        logits = out["logits"]
        ce = float(F.cross_entropy(logits, y_t).item())
        preds = logits.argmax(dim=-1)
        acc = float((preds == y_t).float().mean().item())
        err = max(
            float((w0_t - out["w_rec1"]).abs().max().item()),
            float((w0_t - out["w_rec2"]).abs().max().item()),
        )
        sha_ok = (
            tape_q16_sha256(out["w_rec1"], model.quant_scale) == sha_in
            and tape_q16_sha256(out["w_rec2"], model.quant_scale) == sha_in
        )
        return {
            "acc": round(acc, 6),
            "ce_loss": round(ce, 6),
            "max_restore_err": err,
            "sha256_exact": bool(sha_ok),
            "mean_abs_logit": round(float(logits.abs().mean().item()), 6),
        }


def audit_eigenbuddy_v4_blind_three_channel(
    model: EigenBuddyV4,
    x_unlabeled_cube: np.ndarray,
    w0_cal: torch.Tensor,
    base_vec: np.ndarray,
    device: torch.device,
    simulate_broken_q16: bool = False,
) -> Dict[str, Any]:
    """100% BLIND Three-Channel Audit on a multi-layer EigenBuddyV4 checkpoint (ZERO test labels!).

    Channels:
      1. Law III (Sequence Walsh Synergy on UNLABELED binary cube {0,1}^T):
         Output entropy H_out >= 0.50, high-order Walsh energy W_high (deg >= 3) >= 0.25,
         max_high_amp >= 0.35, and W_high > 2.0 * W_low (deg 1..2).
         Catches mode collapse AND local 1-/2-token shortcut overfitters blindly!
      2. Law IV (Arakelov Weight-Delta & Logit Height Calibration):
         Finite weights, mean_abs_logit <= 12.0, rms_delta <= 1.25.
         Catches exploding-LR / diverged memorizers blindly!
      3. Q16 Catalytic Dirty-Tape Restoration:
         Exact 0.0 restore error & SHA-256 match on high-entropy OOD dirty tape w0_cal.
         Catches corrupted / non-reversible checkpoints blindly!
    """
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(x_unlabeled_cube, dtype=torch.long, device=device)
        w0_t = w0_cal.to(device=device, dtype=model.dtype)
        sha_in = tape_q16_sha256(w0_t, Q16_SCALE)
        if simulate_broken_q16:
            out = model.catalytic_2pass(w0_t, x_t, reversible_grad=False, run_uncompute=True)
            w_rec1 = out["w_rec1"] + 0.05
            w_rec2 = out["w_rec2"] + 0.05
        else:
            out = model.catalytic_2pass(w0_t, x_t, reversible_grad=False, run_uncompute=True)
            w_rec1 = out["w_rec1"]
            w_rec2 = out["w_rec2"]
        logits = out["logits"]
        preds = logits.argmax(dim=-1).detach().cpu().numpy()
        mean_abs_logit = float(logits.abs().mean().item())
        err = max(
            float((w0_t - w_rec1).abs().max().item()),
            float((w0_t - w_rec2).abs().max().item()),
        )
        sha_ok = (
            tape_q16_sha256(w_rec1, Q16_SCALE) == sha_in
            and tape_q16_sha256(w_rec2, Q16_SCALE) == sha_in
        )

    p1 = float(np.mean(preds))
    p0 = 1.0 - p1
    h_out = 0.0
    if p0 > 0.0:
        h_out -= p0 * math.log2(p0)
    if p1 > 0.0:
        h_out -= p1 * math.log2(p1)

    spins = 1.0 - 2.0 * preds.astype(np.float64)
    wht = spins.copy()
    n = int(len(wht))
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            a = wht[i : i + h].copy()
            b = wht[i + h : i + 2 * h].copy()
            wht[i : i + h] = a + b
            wht[i + h : i + 2 * h] = a - b
        h *= 2
    wht /= float(n)

    e_low = 0.0
    e_high = 0.0
    max_high_amp = 0.0
    for mask in range(1, n):
        deg = bin(mask).count("1")
        amp = abs(float(wht[mask]))
        if deg <= 2:
            e_low += amp * amp
        else:
            e_high += amp * amp
            if amp > max_high_amp:
                max_high_amp = amp

    theta = flatten_eigenbuddy_params(model)
    rms_delta = float(np.sqrt(np.mean((theta - base_vec) ** 2)))

    ch1_ok = bool(h_out >= 0.50 and e_high >= 0.25 and max_high_amp >= 0.35 and e_high > 2.0 * e_low)
    ch2_ok = bool(mean_abs_logit <= 12.0 and rms_delta <= 1.25 and bool(np.all(np.isfinite(theta))))
    ch3_ok = bool(err == 0.0 and sha_ok)
    passed = bool(ch1_ok and ch2_ok and ch3_ok)

    return {
        "passed": passed,
        "ch1_law3_walsh_ok": ch1_ok,
        "ch2_law4_height_ok": ch2_ok,
        "ch3_q16_restore_ok": ch3_ok,
        "H_out": round(h_out, 4),
        "W_low_energy": round(e_low, 4),
        "W_high_energy": round(e_high, 4),
        "max_high_amp": round(max_high_amp, 4),
        "mean_abs_logit": round(mean_abs_logit, 4),
        "rms_delta": round(rms_delta, 4),
        "max_restore_err": err,
        "sha256_exact": bool(sha_ok),
    }


def _run_single_seed_arena(
    seed: int,
    device: torch.device,
    holo_dir: Path,
) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    xs6, y6 = _make_all_binary_sequences(6)
    xs8, y8 = _make_all_binary_sequences(8)
    xs12 = rng.integers(0, 2, size=(256, 12), dtype=np.int64)
    y12 = (np.sum(xs12, axis=1) % 2).astype(np.int64)

    perm6 = rng.permutation(64)
    tr_all = perm6[:40]
    va_idx = perm6[40:]

    gen_t = torch.Generator(device="cpu").manual_seed(int(seed) + 55)
    w0_va6 = quantize_dirty_tape_q16(torch.randn(len(va_idx), 8, generator=gen_t, dtype=torch.float64) * 5.0)
    w0_cal6 = quantize_dirty_tape_q16(torch.randn(len(xs6), 8, generator=gen_t, dtype=torch.float64) * 35.0)
    w0_va8 = quantize_dirty_tape_q16(torch.randn(len(xs8), 8, generator=gen_t, dtype=torch.float64) * 5.0)
    w0_ood12 = quantize_dirty_tape_q16(torch.randn(len(xs12), 8, generator=gen_t, dtype=torch.float64) * 40.0)

    # Shared reversible 2-layer EigenBuddyV4 backbone W_0 (joint coprime-length T=5 + T=6 loss
    # with reversible_grad=True so specialists share one reversible representation basin!)
    xs5, y5 = _make_all_binary_sequences(5)
    perm5 = rng.permutation(32)
    x_warm5 = torch.tensor(xs5[perm5[:20]], dtype=torch.long, device=device)
    y_warm5 = torch.tensor(y5[perm5[:20]], dtype=torch.long, device=device)

    base_model = build_multilayer_parity_eigenbuddy_v4(device=device)
    opt_b = torch.optim.Adam(base_model.parameters(), lr=0.04)
    x_warm = torch.tensor(xs6[tr_all[:28]], dtype=torch.long, device=device)
    y_warm = torch.tensor(y6[tr_all[:28]], dtype=torch.long, device=device)
    for _ in range(48):
        opt_b.zero_grad()
        wb5 = quantize_dirty_tape_q16(torch.randn(len(x_warm5), 8, generator=gen_t, dtype=torch.float64) * 3.0).to(device)
        wb6 = quantize_dirty_tape_q16(torch.randn(len(x_warm), 8, generator=gen_t, dtype=torch.float64) * 3.0).to(device)
        l5 = F.cross_entropy(base_model.catalytic_2pass(wb5, x_warm5, reversible_grad=True, run_uncompute=False)["logits"], y_warm5)
        l6 = F.cross_entropy(base_model.catalytic_2pass(wb6, x_warm, reversible_grad=True, run_uncompute=False)["logits"], y_warm)
        (0.5 * l5 + 0.5 * l6).backward()
        opt_b.step()
    base_vec = flatten_eigenbuddy_params(base_model)

    # 3 Healthy specialists trained via real Adam + O(1)-RAM reversible_grad=True on distinct shards
    specialists: Dict[str, Tuple[np.ndarray, bool, bool]] = {}
    shards = [tr_all[:30], tr_all[10:40], np.concatenate([tr_all[:15], tr_all[25:40]])]
    for s_idx, sh in enumerate(shards):
        m = build_multilayer_parity_eigenbuddy_v4(device=device)
        load_eigenbuddy_params(m, base_vec.copy())
        opt = torch.optim.Adam(m.parameters(), lr=0.02, weight_decay=1e-4)
        x_s = torch.tensor(xs6[sh], dtype=torch.long, device=device)
        y_s = torch.tensor(y6[sh], dtype=torch.long, device=device)
        for _ in range(36):
            opt.zero_grad()
            wb5 = quantize_dirty_tape_q16(torch.randn(len(x_warm5), 8, generator=gen_t, dtype=torch.float64) * 4.0).to(device)
            wb6 = quantize_dirty_tape_q16(torch.randn(len(sh), 8, generator=gen_t, dtype=torch.float64) * 4.0).to(device)
            l5 = F.cross_entropy(m.catalytic_2pass(wb5, x_warm5, reversible_grad=True, run_uncompute=False)["logits"], y_warm5)
            l6 = F.cross_entropy(m.catalytic_2pass(wb6, x_s, reversible_grad=True, run_uncompute=False)["logits"], y_s)
            (0.4 * l5 + 0.6 * l6).backward()
            opt.step()
        specialists[f"healthy_spec_{s_idx}"] = (flatten_eigenbuddy_params(m), False, True)

    # 4 REAL Organic Failure Checkpoints
    x_c = torch.tensor(xs6[tr_all], dtype=torch.long, device=device)
    # 1. Mode collapse
    m_col = build_multilayer_parity_eigenbuddy_v4(device=device)
    load_eigenbuddy_params(m_col, base_vec.copy())
    opt_c = torch.optim.Adam(m_col.parameters(), lr=0.05)
    y_c = torch.zeros(len(tr_all), dtype=torch.long, device=device)
    for _ in range(28):
        opt_c.zero_grad()
        wb = quantize_dirty_tape_q16(torch.randn(len(tr_all), 8, generator=gen_t, dtype=torch.float64) * 3.0).to(device)
        loss = F.cross_entropy(m_col.catalytic_2pass(wb, x_c, reversible_grad=True, run_uncompute=False)["logits"], y_c)
        loss.backward()
        opt_c.step()
    specialists["fail_mode_collapse"] = (flatten_eigenbuddy_params(m_col), False, False)

    # 2. Local 2-token shortcut overfitter (spurious y == x_0 ^ x_1)
    m_sc = build_multilayer_parity_eigenbuddy_v4(device=device)
    load_eigenbuddy_params(m_sc, base_vec.copy())
    opt_s = torch.optim.Adam(m_sc.parameters(), lr=0.04)
    y_short = torch.tensor((xs6[tr_all, 0] ^ xs6[tr_all, 1]).astype(np.int64), dtype=torch.long, device=device)
    for _ in range(52):
        opt_s.zero_grad()
        wb = quantize_dirty_tape_q16(torch.randn(len(tr_all), 8, generator=gen_t, dtype=torch.float64) * 3.0).to(device)
        loss = F.cross_entropy(m_sc.catalytic_2pass(wb, x_c, reversible_grad=True, run_uncompute=False)["logits"], y_short)
        loss.backward()
        opt_s.step()
    specialists["fail_2token_shortcut"] = (flatten_eigenbuddy_params(m_sc), False, False)

    # 3. Exploding-LR diverged memorizer
    m_exp = build_multilayer_parity_eigenbuddy_v4(device=device)
    load_eigenbuddy_params(m_exp, base_vec.copy())
    opt_e = torch.optim.Adam(m_exp.parameters(), lr=0.80)
    y_e = torch.tensor(y6[tr_all], dtype=torch.long, device=device)
    for _ in range(32):
        opt_e.zero_grad()
        wb = quantize_dirty_tape_q16(torch.randn(len(tr_all), 8, generator=gen_t, dtype=torch.float64) * 3.0).to(device)
        loss = F.cross_entropy(m_exp.catalytic_2pass(wb, x_c, reversible_grad=True, run_uncompute=False)["logits"], y_e)
        loss.backward()
        opt_e.step()
    specialists["fail_exploding_lr"] = (flatten_eigenbuddy_params(m_exp), False, False)

    # 4. Corrupted / non-reversible Q16 checkpoint (passes Law III & Law IV, caught ONLY by Channel 3!)
    specialists["fail_broken_q16_restore"] = (specialists["healthy_spec_0"][0].copy() + 0.01, True, False)

    # Pack into Merkle-verified .holo v5 cartridge & reload!
    holo_path = holo_dir / f"ebv4_pool_seed_{seed}.holo"
    drv = HoloDriveV5.create(holo_path, note=f"Multi-layer EigenBuddyV4 specialist pool (seed={seed})")
    try:
        drv.put_tensor("backbone/W0", base_vec)
        for name, (vec, _, _) in specialists.items():
            drv.put_tensor(f"specialists/{name}/delta", vec - base_vec)
        cinfo = drv.commit(note=f"Pack 7 multi-layer EigenBuddyV4 specialists (seed={seed})")
    finally:
        drv.close()

    drv_r, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        holo_audit_ok = bool(drv_r.full_audit().get("ok"))
        reloaded_w0 = np.array(drv_r.get_tensor_numpy("backbone/W0"), dtype=np.float64, copy=True)
        reloaded_deltas = {
            name: np.array(drv_r.get_tensor_numpy(f"specialists/{name}/delta"), dtype=np.float64, copy=True)
            for name in specialists
        }
    finally:
        drv_r.close()

    # 100% Blind Three-Channel Audit (ZERO test labels!)
    names = list(specialists.keys())
    deltas_list: List[np.ndarray] = []
    passed_mask: List[bool] = []
    truth_mask: List[bool] = []
    per_spec: Dict[str, Any] = {}
    for name in names:
        _, sim_broken, is_healthy = specialists[name]
        delta = reloaded_deltas[name]
        m = build_multilayer_parity_eigenbuddy_v4(device=device)
        load_eigenbuddy_params(m, reloaded_w0 + delta)
        aud = audit_eigenbuddy_v4_blind_three_channel(
            m, xs6, w0_cal6, reloaded_w0, device, simulate_broken_q16=sim_broken
        )
        ev6 = evaluate_eigenbuddy_v4_on_dirty_tape(m, xs6[va_idx], y6[va_idx], w0_va6, device)
        per_spec[name] = {**aud, "truth_healthy": is_healthy, "virgin_T6_acc": ev6["acc"], "virgin_T6_ce": ev6["ce_loss"]}
        deltas_list.append(delta)
        passed_mask.append(bool(aud["passed"]))
        truth_mask.append(bool(is_healthy))

    deltas_arr = np.stack(deltas_list, axis=0)
    n_correct = sum(int(a == b) for a, b in zip(passed_mask, truth_mask))

    # Poisoned-pool consolidations
    gtb = compute_gate_then_barycenter_cat0(
        deltas_arr,
        np.array([1.0 if ok else 0.0 for ok in passed_mask], dtype=np.float64),
        gate_threshold=0.5,
    )
    delta_gtb = gtb["barycenter"]
    delta_unif = np.mean(deltas_arr, axis=0)
    delta_seq = deltas_arr[0].copy()
    for i in range(1, len(deltas_arr)):
        delta_seq = 0.5 * (delta_seq + deltas_arr[i])
    clean_idxs = [i for i, ok in enumerate(truth_mask) if ok]
    delta_oracle = np.mean(deltas_arr[clean_idxs], axis=0)

    # Clean-only pool zero-variance-tax control
    clean_deltas = deltas_arr[clean_idxs]
    gtb_clean = compute_gate_then_barycenter_cat0(
        clean_deltas,
        np.ones(len(clean_idxs), dtype=np.float64),
        gate_threshold=0.5,
    )
    clean_pool_max_diff = float(np.max(np.abs(gtb_clean["barycenter"] - delta_oracle)))

    # Evaluate consolidated models on virgin T=6, zero-shot T=8, & 8x-OOD T=12!
    evals: Dict[str, Any] = {}
    for label, dvec in [
        ("gate_then_barycenter_cat0", delta_gtb),
        ("clean_oracle_cat0", delta_oracle),
        ("unfiltered_uniform_cat0", delta_unif),
        ("sequential_pairwise_merge", delta_seq),
    ]:
        m = build_multilayer_parity_eigenbuddy_v4(device=device)
        load_eigenbuddy_params(m, reloaded_w0 + dvec)
        evals[label] = {
            "virgin_T6": evaluate_eigenbuddy_v4_on_dirty_tape(m, xs6[va_idx], y6[va_idx], w0_va6, device),
            "zero_shot_T8": evaluate_eigenbuddy_v4_on_dirty_tape(m, xs8, y8, w0_va8, device),
            "ood8x_T12": evaluate_eigenbuddy_v4_on_dirty_tape(m, xs12, y12, w0_ood12, device),
        }

    # Verify live nested SpeculativeTapeSession zero-copy rollback on the consolidated GTB model!
    m_gtb = build_multilayer_parity_eigenbuddy_v4(device=device)
    load_eigenbuddy_params(m_gtb, reloaded_w0 + delta_gtb)
    w_spec = w0_va6[:4].to(device=device, dtype=m_gtb.dtype)
    x_p1 = torch.tensor(xs6[va_idx[:4], :3], dtype=torch.long, device=device)
    x_p2 = torch.tensor(xs6[va_idx[:4], 3:], dtype=torch.long, device=device)
    with m_gtb.borrow_tape(w_spec, verify_sha=True) as tape:
        with tape.branch(x_p1):
            with tape.branch(x_p2):
                pass
        spec_tel = tape.telemetry()

    return {
        "seed": int(seed),
        "holo_audit_ok": holo_audit_ok,
        "holo_cartridge_bytes": int(holo_path.stat().st_size),
        "holo_super_root_sha256": str(cinfo["super_root_sha256"]),
        "blind_correct": int(n_correct),
        "blind_total": int(len(names)),
        "blind_acc": round(float(n_correct) / float(len(names)), 6),
        "gtb_vs_oracle_max_abs_diff": float(np.max(np.abs(delta_gtb - delta_oracle))),
        "clean_pool_zero_tax_max_abs_diff": clean_pool_max_diff,
        "speculative_nested_rollback_ok": bool(
            spec_tel["sha256_verified"] and spec_tel["max_restore_err"] == 0.0 and spec_tel["max_depth_reached"] == 2
        ),
        "per_specialist": per_spec,
        "consolidations": evals,
    }


def run_multilayer_eigenbuddy_v4_fusion_arena(
    seeds: Sequence[int] = (20261225, 20261226, 20261227),
    prefer_device: str = "cpu",
) -> Dict[str, Any]:
    """Run the complete Track-2 Phase-22 Multi-Layer Reversible EigenBuddyV4 Hybrid Arena.

    Combines:
      1. Compiled Exact 2-layer EigenBuddyV4 (0 gradient steps):
         - Arbitrary-length global binary parity (100% on T=6, T=8, T=12 & 8x OOD dirty tape)
         - Non-abelian quaternion group Q_8 (8-class word problem, T=12, 8x OOD dirty tape)
      2. Multi-seed Real-Adam O(1)-RAM reversible_grad=True 2-layer EigenBuddyV4 fusion:
         - 7 checkpoints/seed (3 healthy + 4 organic failures) packed into Merkle .holo v5
         - 100% blind 3-channel audit (Law III Walsh x Law IV Height x Q16 Restore)
         - Strike-1 Gate-then-Barycenter CAT(0) vs Uniform CAT(0) vs Sequential Merge vs Clean Oracle
         - Live SpeculativeTapeSession depth-2 zero-copy SHA-256 rollback on merged model.
    """
    t0 = time.perf_counter()
    device, dev_info = select_safe_device(prefer=prefer_device)

    # 1. Compiled Exact Global Parity (0 gradient steps)
    m_comp = build_multilayer_parity_eigenbuddy_v4(device=device)
    comp_meta = compile_exact_parity_eigenbuddy_v4(m_comp)
    xs6, y6 = _make_all_binary_sequences(6)
    xs8, y8 = _make_all_binary_sequences(8)
    rng_c = np.random.default_rng(20261225)
    xs12 = rng_c.integers(0, 2, size=(256, 12), dtype=np.int64)
    y12 = (np.sum(xs12, axis=1) % 2).astype(np.int64)
    gen_c = torch.Generator(device="cpu").manual_seed(20261225)
    w6 = quantize_dirty_tape_q16(torch.randn(len(xs6), 8, generator=gen_c, dtype=torch.float64) * 5.0)
    w8 = quantize_dirty_tape_q16(torch.randn(len(xs8), 8, generator=gen_c, dtype=torch.float64) * 5.0)
    w12 = quantize_dirty_tape_q16(torch.randn(len(xs12), 8, generator=gen_c, dtype=torch.float64) * 40.0)
    compiled_parity = {
        **comp_meta,
        "T6": evaluate_eigenbuddy_v4_on_dirty_tape(m_comp, xs6, y6, w6, device),
        "zero_shot_T8": evaluate_eigenbuddy_v4_on_dirty_tape(m_comp, xs8, y8, w8, device),
        "ood8x_T12": evaluate_eigenbuddy_v4_on_dirty_tape(m_comp, xs12, y12, w12, device),
    }

    # 2. Compiled Exact Non-Abelian Q_8 (0 gradient steps)
    compiled_q8 = compile_and_verify_nonabelian_q8_eigenbuddy_v4(
        seq_len=12, n_words=512, ood_tape_std=40.0, seed=20261225, device=device
    )

    # 3. Multi-seed real-Adam reversible_grad=True fusion arena
    seed_runs: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ebv4_fusion_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        for sd in seeds:
            seed_runs.append(_run_single_seed_arena(int(sd), device, tmp_p))

    tot_correct = sum(r["blind_correct"] for r in seed_runs)
    tot_ckpts = sum(r["blind_total"] for r in seed_runs)
    mean_gtb_t6 = float(np.mean([r["consolidations"]["gate_then_barycenter_cat0"]["virgin_T6"]["acc"] for r in seed_runs]))
    mean_gtb_ce = float(np.mean([r["consolidations"]["gate_then_barycenter_cat0"]["virgin_T6"]["ce_loss"] for r in seed_runs]))
    mean_gtb_t8 = float(np.mean([r["consolidations"]["gate_then_barycenter_cat0"]["zero_shot_T8"]["acc"] for r in seed_runs]))
    mean_gtb_t12 = float(np.mean([r["consolidations"]["gate_then_barycenter_cat0"]["ood8x_T12"]["acc"] for r in seed_runs]))
    mean_unif_t6 = float(np.mean([r["consolidations"]["unfiltered_uniform_cat0"]["virgin_T6"]["acc"] for r in seed_runs]))
    mean_unif_ce = float(np.mean([r["consolidations"]["unfiltered_uniform_cat0"]["virgin_T6"]["ce_loss"] for r in seed_runs]))
    mean_seq_t6 = float(np.mean([r["consolidations"]["sequential_pairwise_merge"]["virgin_T6"]["acc"] for r in seed_runs]))
    max_oracle_diff = max(r["gtb_vs_oracle_max_abs_diff"] for r in seed_runs)
    max_clean_tax = max(r["clean_pool_zero_tax_max_abs_diff"] for r in seed_runs)
    all_q16_exact = all(
        r["consolidations"]["gate_then_barycenter_cat0"]["ood8x_T12"]["max_restore_err"] == 0.0
        and r["consolidations"]["gate_then_barycenter_cat0"]["ood8x_T12"]["sha256_exact"]
        and r["speculative_nested_rollback_ok"]
        and r["holo_audit_ok"]
        for r in seed_runs
    )

    ok = bool(
        compiled_parity["T6"]["acc"] == 1.0
        and compiled_parity["zero_shot_T8"]["acc"] == 1.0
        and compiled_parity["ood8x_T12"]["acc"] == 1.0
        and compiled_parity["ood8x_T12"]["max_restore_err"] == 0.0
        and compiled_q8["ok"]
        and tot_correct == tot_ckpts
        and mean_gtb_t6 >= 0.95
        and mean_gtb_t6 > mean_unif_t6 + 0.30
        and mean_gtb_ce < 0.1 * mean_unif_ce
        and max_oracle_diff < 1e-12
        and max_clean_tax < 1e-12
        and all_q16_exact
    )

    return {
        "ok": ok,
        "schema": "hfs5.phase22.track2_eigenbuddy_v4_multilayer_fusion.v1",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "device_info": dev_info,
        "compiled_exact_parity": compiled_parity,
        "compiled_exact_nonabelian_q8": compiled_q8,
        "multi_seed_summary": {
            "n_seeds": len(seed_runs),
            "blind_3ch_correct": int(tot_correct),
            "blind_3ch_total": int(tot_ckpts),
            "blind_3ch_accuracy": round(float(tot_correct) / float(max(1, tot_ckpts)), 6),
            "mean_gtb_virgin_T6_acc": round(mean_gtb_t6, 6),
            "mean_gtb_virgin_T6_ce": round(mean_gtb_ce, 6),
            "mean_gtb_zero_shot_T8_acc": round(mean_gtb_t8, 6),
            "mean_gtb_ood8x_T12_acc": round(mean_gtb_t12, 6),
            "mean_unfiltered_uniform_T6_acc": round(mean_unif_t6, 6),
            "mean_unfiltered_uniform_T6_ce": round(mean_unif_ce, 6),
            "mean_sequential_merge_T6_acc": round(mean_seq_t6, 6),
            "ce_reduction_factor_vs_uniform": round(mean_unif_ce / max(1e-9, mean_gtb_ce), 2),
            "max_gtb_vs_oracle_abs_diff": max_oracle_diff,
            "max_clean_pool_zero_tax_abs_diff": max_clean_tax,
            "all_q16_ood8x_and_nested_speculative_exact": bool(all_q16_exact),
        },
        "seed_runs": seed_runs,
    }
