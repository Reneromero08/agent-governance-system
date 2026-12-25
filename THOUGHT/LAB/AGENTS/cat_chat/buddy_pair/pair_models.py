"""Two-Buddy architecture, capped J-space channel, and matched-cost baselines.

Reuses UNMODIFIED peer modules strictly via import:
  - EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 (EigenBuddyV4, SpeculativeTapeSession)
  - EIGEN_HOLO.holo.container.HoloDriveV5
  - catos/v4/python/holo_drive_v5_bridge.CatOSHoloV5Vault
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
CATOS_PY = LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "neon_compass_aids" / "catos" / "v4" / "python"
for _p in (str(LAB_ROOT), str(CATOS_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import EigenBuddyV4  # noqa: E402
from EIGEN_HOLO.holo.container import HoloDriveV5  # noqa: E402
from holo_drive_v5_bridge import CatOSHoloV5Vault  # noqa: E402

J_DIM = 32
CAP_BYTES = 256  # 32 * float64 = 256 bytes per round (matches Neo3000 OP222/OP223 J-space cap)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def tape_sha256_q16(t: torch.Tensor, scale: float = 65536.0) -> str:
    q = torch.round(t.detach().cpu() * scale).to(torch.int64).numpy().tobytes()
    return hashlib.sha256(q).hexdigest()


def q16_tapes(n: int, d_total: int, scale: float, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-scale, scale, size=(n, d_total)).astype(np.float64)
    return torch.from_numpy(np.round(raw * 65536.0) / 65536.0)


def make_j_frame(seed: int, dim: int = J_DIM) -> np.ndarray:
    """Fixed orthonormal J-space basis (float64) matching OP223 convention."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return q.astype(np.float64)


def cap_j_vector(vec: torch.Tensor) -> torch.Tensor:
    """Enforce exact 256-byte (32 x float64) J-space channel cap."""
    assert vec.shape[-1] == J_DIM and vec.dtype == torch.float64
    assert vec.shape[-1] * 8 == CAP_BYTES
    return vec


def make_buddy(in_dim: int, out_dim: int, cfg: Dict[str, Any], hid_override: Optional[int] = None) -> EigenBuddyV4:
    mcfg = cfg["model"]
    return EigenBuddyV4(
        in_dim=in_dim,
        d_half=mcfg["d_half"],
        c_clean=mcfg["c_clean"],  # 0 => S_clean = 0 clean recurrent scalars crossing steps
        hid_dim=int(hid_override if hid_override is not None else mcfg["hid_dim"]),
        out_dim=out_dim,
        n_layers=mcfg["n_layers"],
        unitary_cayley=mcfg["unitary_cayley"],
        unitary_mode=mcfg["unitary_mode"],
        quant_scale=mcfg["quant_scale"],
        shear_bound=mcfg["shear_bound"],
        auto_trans_scale=mcfg["auto_trans_scale"],
        dtype=torch.float64,
    )


class PairedEigenBuddies(nn.Module):
    """Two distinct EigenBuddyV4 agents communicating over a capped 256B J-space channel.

    - Buddy A (symbol-graph owner, PRIVATE `nm` stats):
        Writes `x_A` onto borrowed dirty tape `W_A` (c_clean=0), emits 1 capped
        J-space vector `m_A in R^32` (float64 = 256 B) projected through fixed frame `Q_A`.
    - Buddy B (packaging/decision owner, PRIVATE archive bits + retained belief):
        Phase 1 (WRITE): consumes `[is_arch_left, 0]` + received `m_A` (projected via `Q_B`)
                         onto borrowed dirty tape `W_B` (c_clean=0).
        Phase 2 (LATE READ, no replay): consumes late evidence `e = [0, is_arch_right]` on top
                         of live `W_B`, emits 2-class logits `[STABILITY=0, REVISE=1]`.
    """

    def __init__(self, cfg: Dict[str, Any], frame_seed: int = 22301) -> None:
        super().__init__()
        self.buddy_a = make_buddy(in_dim=6, out_dim=J_DIM, cfg=cfg)
        # Buddy B reads 4-dim phase-1 token (is_arch_left, 0, msg_proj_0, msg_proj_1... wait:
        # feed full 32-dim J-space vector m_A via a learned read-only projection inside Buddy B's input!).
        self.buddy_b = make_buddy(in_dim=4, out_dim=2, cfg=cfg)
        # Project capped 32-dim J-space vector into Buddy B's 2-dim msg input slot (fixed random Q or linear).
        qa = make_j_frame(frame_seed, J_DIM)
        qb = make_j_frame(frame_seed + 1, J_DIM)
        self.register_buffer("frame_a", torch.from_numpy(qa))
        self.register_buffer("frame_b", torch.from_numpy(qb))
        # Buddy B's linear receiver on the capped 32-dim J-space vector (charged in total params!).
        self.msg_rx = nn.Linear(J_DIM, 2, dtype=torch.float64)
        self.d_total = self.buddy_a.d_total

    def encode_message(
        self, w0_a: torch.Tensor, feat_a: torch.Tensor, run_uncompute: bool = True
    ) -> Dict[str, torch.Tensor]:
        x_a = feat_a.unsqueeze(1)  # (N, 1, 6)
        res_a = self.buddy_a.catalytic_2pass(w0_a, x_a, run_uncompute=run_uncompute)
        # Emit strictly 1 capped 32-dim float64 J-space vector (256 B) in Buddy A's frame.
        raw_j = torch.tanh(res_a["logits"]) @ self.frame_a
        msg = cap_j_vector(raw_j)
        return {"msg": msg, "res_a": res_a}

    def phase1_write_b(
        self,
        w0_b: torch.Tensor,
        is_arch_left: torch.Tensor,
        msg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """WRITE Buddy B's Phase-1 state (private is_arch_left + received capped m_A) onto W_B."""
        msg_rx = self.msg_rx(msg @ self.frame_b.T)  # (N, 2)
        # Phase-1 input token: [is_arch_left, 0 (late masked), msg_rx_0, msg_rx_1]
        zeros = torch.zeros_like(is_arch_left)
        x_p1 = torch.stack([is_arch_left, zeros, msg_rx[:, 0], msg_rx[:, 1]], dim=-1).unsqueeze(1)
        u1, _ = self.buddy_b.build_conditioning_seq(x_p1)
        e_q = self.buddy_b.block._quant(self.buddy_b.e_init).to(dtype=w0_b.dtype)
        w1_b = self.buddy_b.rollout_forward(w0_b + e_q, u1, reversible_grad=False, apply_translation=True)
        w2_b = self.buddy_b.rollout_forward(w0_b, u1, reversible_grad=False, apply_translation=False)
        return w1_b, w2_b, x_p1

    def phase2_read_b(
        self,
        w1_b: torch.Tensor,
        w2_b: torch.Tensor,
        is_arch_right: torch.Tensor,
    ) -> torch.Tensor:
        """LATE READ on top of live W_B (NO replay of Phase 1!)."""
        zeros = torch.zeros_like(is_arch_right)
        x_p2 = torch.stack([zeros, is_arch_right, zeros, zeros], dim=-1).unsqueeze(1)
        u2, _ = self.buddy_b.build_conditioning_seq(x_p2)
        w1_f = self.buddy_b.rollout_forward(w1_b, u2, reversible_grad=False, apply_translation=True)
        w2_f = self.buddy_b.rollout_forward(w2_b, u2, reversible_grad=False, apply_translation=False)
        delta = (w1_f - w2_f).to(dtype=self.buddy_b.dtype)
        return self.buddy_b.head(delta)

    def forward_train(
        self,
        w0_a: torch.Tensor,
        w0_b: torch.Tensor,
        feat_a: torch.Tensor,
        is_arch_left: torch.Tensor,
        is_arch_right: torch.Tensor,
        msg_override: Optional[torch.Tensor] = None,
        run_uncompute: bool = True,
    ) -> Dict[str, torch.Tensor]:
        enc = self.encode_message(w0_a, feat_a, run_uncompute=run_uncompute)
        msg = enc["msg"] if msg_override is None else msg_override
        msg_rx = self.msg_rx(msg @ self.frame_b.T)
        zeros = torch.zeros_like(is_arch_left)
        x_p1 = torch.stack([is_arch_left, zeros, msg_rx[:, 0], msg_rx[:, 1]], dim=-1).unsqueeze(1)
        x_p2 = torch.stack([zeros, is_arch_right, zeros, zeros], dim=-1).unsqueeze(1)
        res_b = self.buddy_b.catalytic_2pass(w0_b, torch.cat([x_p1, x_p2], dim=1), run_uncompute=run_uncompute)
        return {
            "logits": res_b["logits"],
            "msg": msg,
            "res_a": enc["res_a"],
            "res_b": res_b,
        }


class SingleOrCappedBuddy(nn.Module):
    """Single EigenBuddyV4 matched to total (Buddy A + Buddy B) parameter count."""

    def __init__(self, in_dim: int, target_params: int, cfg: Dict[str, Any]) -> None:
        super().__init__()
        best_h, best_d = 16, 10**9
        for h in range(16, 256):
            p = count_params(make_buddy(in_dim, 2, cfg, hid_override=h))
            if abs(p - target_params) < best_d:
                best_d = abs(p - target_params)
                best_h = h
        self.buddy = make_buddy(in_dim, 2, cfg, hid_override=best_h)
        self.d_total = self.buddy.d_total

    def forward_x(self, w0: torch.Tensor, x: torch.Tensor, run_uncompute: bool = True) -> Dict[str, torch.Tensor]:
        return self.buddy.catalytic_2pass(w0, x, run_uncompute=run_uncompute)


class IrreversiblePairGRU(nn.Module):
    """Capacity-matched irreversible two-GRU baseline under the same 256B J-space cap."""

    def __init__(self, target_params: int, d_total: int) -> None:
        super().__init__()
        self.d_total = d_total
        best_h, best_d = 8, 10**9
        for h in range(8, 128):
            cand = self._build(h, d_total)
            p = count_params(cand)
            if abs(p - target_params) < best_d:
                best_d = abs(p - target_params)
                best_h = h
        built = self._build(best_h, d_total)
        self.gru_a = built.gru_a
        self.head_a = built.head_a
        self.gru_b = built.gru_b
        self.head_b = built.head_b
        self.restore_a = built.restore_a
        self.restore_b = built.restore_b

    @staticmethod
    def _build(h: int, d_total: int) -> nn.Module:
        m = nn.Module()
        m.gru_a = nn.GRU(6 + d_total, h, batch_first=True, dtype=torch.float64)
        m.head_a = nn.Linear(h, J_DIM, dtype=torch.float64)
        m.restore_a = nn.Linear(h, d_total, dtype=torch.float64)
        m.gru_b = nn.GRU(2 + J_DIM + d_total, h, batch_first=True, dtype=torch.float64)
        m.head_b = nn.Linear(h, 2, dtype=torch.float64)
        m.restore_b = nn.Linear(h, d_total, dtype=torch.float64)
        return m

    def forward_pair(self, w0_a, w0_b, feat_a, arch_l, arch_r):
        _, ha = self.gru_a(torch.cat([feat_a, w0_a], dim=-1).unsqueeze(1))
        ha = ha.squeeze(0)
        msg = torch.tanh(self.head_a(ha))
        inp_b = torch.cat([arch_l.unsqueeze(-1), arch_r.unsqueeze(-1), msg, w0_b], dim=-1).unsqueeze(1)
        _, hb = self.gru_b(inp_b)
        hb = hb.squeeze(0)
        return {
            "logits": self.head_b(hb),
            "w_rec_a": self.restore_a(ha),
            "w_rec_b": self.restore_b(hb),
        }


class CentralizedCappedMLP(nn.Module):
    """Centralized MLP seeing ONLY capped 256B message m_A + Buddy B's 2 packaging bits."""

    def __init__(self, target_params: int) -> None:
        super().__init__()
        best_h, best_d = 8, 10**9
        for h in range(8, 256):
            p = count_params(nn.Sequential(
                nn.Linear(J_DIM + 2, h, dtype=torch.float64), nn.GELU(),
                nn.Linear(h, h, dtype=torch.float64), nn.GELU(),
                nn.Linear(h, 2, dtype=torch.float64),
            ))
            if abs(p - target_params) < best_d:
                best_d = abs(p - target_params)
                best_h = h
        self.net = nn.Sequential(
            nn.Linear(J_DIM + 2, best_h, dtype=torch.float64), nn.GELU(),
            nn.Linear(best_h, best_h, dtype=torch.float64), nn.GELU(),
            nn.Linear(best_h, 2, dtype=torch.float64),
        )

    def forward(self, msg: torch.Tensor, arch_l: torch.Tensor, arch_r: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([msg, arch_l.unsqueeze(-1), arch_r.unsqueeze(-1)], dim=-1))


class RawForwardingMLP(nn.Module):
    """Plain raw-observation forwarding baseline: receives first 256 raw nm bytes (normalized [0,1])."""

    def __init__(self, target_params: int) -> None:
        super().__init__()
        in_d = CAP_BYTES + 2
        best_h, best_d = 8, 10**9
        for h in range(8, 256):
            p = count_params(nn.Sequential(
                nn.Linear(in_d, h, dtype=torch.float64), nn.GELU(),
                nn.Linear(h, 2, dtype=torch.float64),
            ))
            if abs(p - target_params) < best_d:
                best_d = abs(p - target_params)
                best_h = h
        self.net = nn.Sequential(
            nn.Linear(in_d, best_h, dtype=torch.float64), nn.GELU(),
            nn.Linear(best_h, 2, dtype=torch.float64),
        )

    def forward(self, raw_nm_256: torch.Tensor, arch_l: torch.Tensor, arch_r: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([raw_nm_256, arch_l.unsqueeze(-1), arch_r.unsqueeze(-1)], dim=-1))


def raw_bytes_to_vec(buf: bytes) -> np.ndarray:
    arr = np.zeros(CAP_BYTES, dtype=np.float64)
    b = buf[:CAP_BYTES]
    if b:
        arr[: len(b)] = np.frombuffer(b, dtype=np.uint8).astype(np.float64) / 255.0
    return arr


def mount_pair_in_hfs5(
    holo_path: Path, nonce: bytes, model: PairedEigenBuddies,
    val_score: float, ood_restore_err: float,
) -> Dict[str, Any]:
    """Store & cold-mount both Buddies from one HFS5 container via CatOSHoloV5Vault."""
    drv = HoloDriveV5.create(holo_path, tenant_id=1, master_nonce=nonce, note="buddy_pair_genesis")
    try:
        sd_a = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in model.buddy_a.state_dict().items()}
        sd_b = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in model.buddy_b.state_dict().items()}
        pa = drv.try_promote("buddy_a", sd_a, new_val_score=float(val_score), ood_restore_err=float(ood_restore_err), note="pair_init_a")
        pb = drv.try_promote("buddy_b", sd_b, new_val_score=float(val_score), ood_restore_err=float(ood_restore_err), note="pair_init_b")
        if not (pa["promoted"] and pb["promoted"]):
            raise RuntimeError(f"HFS5 pair seed promotion failed: {pa} {pb}")
    finally:
        drv.close()
    va = CatOSHoloV5Vault(holo_path, group="buddy_a", master_nonce=nonce)
    vb = CatOSHoloV5Vault(holo_path, group="buddy_b", master_nonce=nonce)
    ma = va.cold_mount_into(model.buddy_a, full_audit=True, verify_4k_alignment=True)
    mb = vb.cold_mount_into(model.buddy_b, full_audit=True, verify_4k_alignment=True)
    return {
        "holo_bytes": int(holo_path.stat().st_size),
        "buddy_a_gen": ma["hfs5_generation"],
        "buddy_b_gen": mb["hfs5_generation"],
        "super_root_sha256": mb["super_root_sha256"],
        "tensors_loaded": ma["n_tensors_loaded"] + mb["n_tensors_loaded"],
    }
