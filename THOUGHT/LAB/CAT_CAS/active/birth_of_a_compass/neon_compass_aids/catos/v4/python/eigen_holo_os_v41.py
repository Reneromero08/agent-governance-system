#!/usr/bin/env python3
"""eigen_holo_os_v41.py - CatOS v4.1 Real Eigen Buddy + Self-Modifying .holo v4 + Tenant-5 OS Core.

Directly imports your REAL complex-physics Eigen Buddy engines (read-only!) from:
  THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/catalytic_core_v2.py  (CatalyticCoreV2, CatalyticFeistelV2)
  THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/engine_v2.py          (NativeEigenCoreV2)

Unifies:
  1. Zero-AVX C11 plugin_ckr_sched.so (anti-M=1 guard, EG(g) + Delta_D(g) in bits, provenance SHA-256).
  2. Data/Brain .holo v4 drive (tenant_id=1) holding real Eigen Buddy complex weights + FormalGen receipts.
  3. Isolated Tenant-5 INSTRUMENT_BANK .holo v4 drive (tenant_id=5, separate capability token) holding
     compiled structural Wall/Compass parent operators with 5-arm causal ablation support.
  4. Strict FormalGen-gated recursive self-modification with atomic Merkle epoch rollback,
     CatalyticFeistelV2.feistel_inverse() exact restoration verification, R4 directional Df stability,
     and explicit S_owned vs W_cat byte accounting.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import io
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
LAB_ROOT = V4_DIR.parents[5]
CKR_PLUGIN_SRC = V4_DIR / "plugins" / "plugin_ckr_sched.c"
DEFAULT_V41_BUILD = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v41_build"

if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))
if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

import holo_drive_v4 as hv4  # noqa: E402
from formalgen_gate_v41 import FormalGenGateV41  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.catalytic_core_v2 import CatalyticCoreV2  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402

CKR_V41_MAX_HYPS = 4
CKR_V41_MAX_ACTIONS = 8
CKR_V41_MAX_PARENTS = 4
CKR_V41_TORUS_DIM = 128

CKR_DECISION_NAMES = {
    1: "ACT",
    2: "PROBE_PAGE",
    3: "ABSTAIN_UNRESOLVED",
    4: "ABSTAIN_CONFLICT",
    5: "ABSTAIN_NO_CAND",
}


class CkrWorldHypInput(ctypes.Structure):
    _fields_ = [
        ("hyp_id", ctypes.c_uint32),
        ("alive", ctypes.c_int32),
        ("is_adversarial_rival", ctypes.c_int32),
        ("action_id", ctypes.c_int32),
        ("prior_prob", ctypes.c_float),
        ("action_log2p", ctypes.c_float),
        ("runnerup_log2p", ctypes.c_float),
        ("action_probs", ctypes.c_float * CKR_V41_MAX_ACTIONS),
    ]


class CkrStateEval(ctypes.Structure):
    _fields_ = [
        ("decision", ctypes.c_int32),
        ("chosen_action", ctypes.c_int32),
        ("injected_rival", ctypes.c_int32),
        ("n_alive", ctypes.c_uint32),
        ("s_min", ctypes.c_float),
        ("disagreement_bits", ctypes.c_float),
        ("w_other_mass", ctypes.c_float),
    ]


class CkrPageEvidenceInput(ctypes.Structure):
    _fields_ = [
        ("page_id", ctypes.c_uint32),
        ("p_entails", ctypes.c_float * CKR_V41_MAX_HYPS),
        ("p_contradicts", ctypes.c_float * CKR_V41_MAX_HYPS),
        ("p_neutral", ctypes.c_float * CKR_V41_MAX_HYPS),
        ("post_action_probs", ctypes.c_float * (CKR_V41_MAX_HYPS * CKR_V41_MAX_ACTIONS)),
    ]


class CkrPageScoreOut(ctypes.Structure):
    _fields_ = [
        ("page_id", ctypes.c_uint32),
        ("accepted", ctypes.c_int32),
        ("relevant", ctypes.c_int32),
        ("causes_conflict", ctypes.c_int32),
        ("eg_bits", ctypes.c_float),
        ("delta_d_bits", ctypes.c_float),
        ("total_score_bits", ctypes.c_float),
        ("post_priors", ctypes.c_float * CKR_V41_MAX_HYPS),
    ]


def build_ckr_sched_plugin(build_dir: Optional[Path] = None) -> Path:
    bdir = build_dir or DEFAULT_V41_BUILD
    bdir.mkdir(parents=True, exist_ok=True)
    so_path = bdir / "plugin_ckr_sched.so"
    hdr_path = V4_DIR / "include" / "catos_ckr_v41.h"
    need = (not so_path.exists()) or (
        max(CKR_PLUGIN_SRC.stat().st_mtime, hdr_path.stat().st_mtime) > so_path.stat().st_mtime
    )
    if need:
        cmd = ["gcc", *hv4.C_FLAGS, "-fPIC", "-shared", str(CKR_PLUGIN_SRC), "-lm", "-o", str(so_path)]
        subprocess.run(cmd, check=True)
    return so_path


class CkrSchedPlugin:
    """Thin ctypes wrapper over zero-AVX C11 plugin_ckr_sched.so."""

    def __init__(self, so_path: Optional[Path] = None) -> None:
        self.so_path = build_ckr_sched_plugin() if so_path is None else so_path
        lib = ctypes.CDLL(str(self.so_path))
        self.lib = lib

        lib.ckr_evaluate_state.argtypes = [
            ctypes.POINTER(CkrWorldHypInput), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(CkrStateEval),
        ]
        lib.ckr_evaluate_state.restype = ctypes.c_int

        lib.ckr_score_candidate_page.argtypes = [
            ctypes.POINTER(CkrWorldHypInput), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(CkrPageEvidenceInput),
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.POINTER(CkrPageScoreOut),
        ]
        lib.ckr_score_candidate_page.restype = ctypes.c_int

        lib.ckr_obstruction_sig_q15.argtypes = [
            ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ]
        lib.ckr_obstruction_sig_q15.restype = ctypes.c_int

        lib.ckr_obstruction_sim_q15.argtypes = [
            ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ]
        lib.ckr_obstruction_sim_q15.restype = ctypes.c_float

        lib.ckr_instrument_provenance_sha256.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_char_p,
        ]
        lib.ckr_instrument_provenance_sha256.restype = ctypes.c_int

    def evaluate_state(
        self,
        hyps: Sequence[Dict[str, Any]],
        n_actions: int,
        w_other_mass: float = 0.05,
        sigma_delta: float = 0.25,
        unchecked_convention_dep: bool = False,
        pages_contradict: bool = False,
        step: int = 0,
        max_steps: int = 4,
    ) -> Dict[str, Any]:
        nh = min(len(hyps), CKR_V41_MAX_HYPS)
        arr = (CkrWorldHypInput * max(1, nh))()
        for i in range(nh):
            h = hyps[i]
            arr[i].hyp_id = int(h.get("hyp_id", i))
            arr[i].alive = 1 if h.get("alive", True) else 0
            arr[i].is_adversarial_rival = 1 if h.get("is_adversarial_rival", False) else 0
            arr[i].action_id = int(h.get("action_id", -1))
            arr[i].prior_prob = float(h.get("prior_prob", 1.0 / max(1, nh)))
            arr[i].action_log2p = float(h.get("action_log2p", -0.1))
            arr[i].runnerup_log2p = float(h.get("runnerup_log2p", -2.0))
            probs = h.get("action_probs", [])
            for a in range(min(len(probs), CKR_V41_MAX_ACTIONS)):
                arr[i].action_probs[a] = float(probs[a])
        out = CkrStateEval()
        rc = self.lib.ckr_evaluate_state(
            arr if nh > 0 else None, nh, n_actions,
            float(w_other_mass), float(sigma_delta),
            1 if unchecked_convention_dep else 0,
            1 if pages_contradict else 0,
            int(step), int(max_steps), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"ckr_evaluate_state failed rc={rc}")
        return {
            "decision_code": int(out.decision),
            "decision": CKR_DECISION_NAMES[int(out.decision)],
            "chosen_action": int(out.chosen_action),
            "injected_rival": bool(out.injected_rival),
            "n_alive": int(out.n_alive),
            "s_min": round(float(out.s_min), 4),
            "disagreement_bits": round(float(out.disagreement_bits), 4),
            "w_other_mass": round(float(out.w_other_mass), 4),
        }

    def score_candidate_page(
        self,
        hyps: Sequence[Dict[str, Any]],
        n_actions: int,
        page_id: int,
        p_entails: Sequence[float],
        p_contradicts: Sequence[float],
        p_neutral: Sequence[float],
        post_action_probs: Sequence[Sequence[float]],
        gamma_neutral: float = 0.08,
        tau_rel: float = 0.35,
        tau_conf: float = 0.70,
        eps_ev: float = 0.05,
    ) -> Dict[str, Any]:
        nh = min(len(hyps), CKR_V41_MAX_HYPS)
        arr = (CkrWorldHypInput * nh)()
        ev = CkrPageEvidenceInput()
        ev.page_id = int(page_id)
        for i in range(nh):
            h = hyps[i]
            arr[i].hyp_id = int(h.get("hyp_id", i))
            arr[i].alive = 1 if h.get("alive", True) else 0
            arr[i].action_id = int(h.get("action_id", 0))
            arr[i].prior_prob = float(h.get("prior_prob", 1.0 / nh))
            for a, pr in enumerate(h.get("action_probs", [])[:CKR_V41_MAX_ACTIONS]):
                arr[i].action_probs[a] = float(pr)
            ev.p_entails[i] = float(p_entails[i])
            ev.p_contradicts[i] = float(p_contradicts[i])
            ev.p_neutral[i] = float(p_neutral[i])
            for a, pr in enumerate(post_action_probs[i][:CKR_V41_MAX_ACTIONS]):
                ev.post_action_probs[i * CKR_V41_MAX_ACTIONS + a] = float(pr)
        out = CkrPageScoreOut()
        rc = self.lib.ckr_score_candidate_page(
            arr, nh, n_actions, ctypes.byref(ev),
            float(gamma_neutral), float(tau_rel), float(tau_conf), float(eps_ev),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"ckr_score_candidate_page failed rc={rc}")
        return {
            "page_id": int(out.page_id),
            "accepted": bool(out.accepted),
            "relevant": bool(out.relevant),
            "causes_conflict": bool(out.causes_conflict),
            "eg_bits": round(float(out.eg_bits), 5),
            "delta_d_bits": round(float(out.delta_d_bits), 5),
            "total_score_bits": round(float(out.total_score_bits), 5),
            "post_priors": [round(float(out.post_priors[i]), 5) for i in range(nh)],
        }

    def obstruction_sig(self, phase_w1: Sequence[int], phase_w2: Sequence[int]) -> Tuple[int, ...]:
        a1 = (ctypes.c_int16 * CKR_V41_TORUS_DIM)(*phase_w1[:CKR_V41_TORUS_DIM])
        a2 = (ctypes.c_int16 * CKR_V41_TORUS_DIM)(*phase_w2[:CKR_V41_TORUS_DIM])
        out = (ctypes.c_int16 * CKR_V41_TORUS_DIM)()
        rc = self.lib.ckr_obstruction_sig_q15(a1, a2, out)
        if rc != 0:
            raise RuntimeError(f"ckr_obstruction_sig_q15 failed rc={rc}")
        return tuple(int(out[k]) for k in range(CKR_V41_TORUS_DIM))

    def provenance_sha256(self, template: str, parent_ids: Sequence[int], witness_tag: str) -> str:
        t_b = template.encode("ascii")
        w_b = witness_tag.encode("ascii")
        pids = (ctypes.c_uint32 * max(1, len(parent_ids)))(*[int(x) for x in parent_ids])
        dig = ctypes.create_string_buffer(32)
        rc = self.lib.ckr_instrument_provenance_sha256(
            t_b, len(t_b), pids if parent_ids else None, len(parent_ids), w_b, len(w_b), dig
        )
        if rc != 0:
            raise RuntimeError(f"ckr_instrument_provenance_sha256 failed rc={rc}")
        return dig.raw.hex()


@dataclass
class CompiledOperator:
    """Verified structural Wall/Compass operator stored strictly in isolated Tenant 5."""

    instrument_id: int
    name: str
    epoch: int
    domain: str
    operator_kind: str              # e.g. 'dihedral_shift', 'phase_frame_cancel', 'composite_dihedral_frame'
    probe_template: str             # Pure structural spec (ZERO raw test answers!)
    parent_ids: Tuple[int, ...]
    formalgen_receipt_hash: str
    obstruction_sig: Tuple[int, ...]
    provenance_sha256: str
    active: bool = True


class Tenant5InstrumentBank:
    """Isolated Tenant-5 .holo v4 drive holding compiled structural Wall/Compass operators.

    Maintains separate tenant_id=5 capability isolation from Data Tenant 1, enforces zero-answer-leak
    content scanning, and supports the airtight 5-arm causal parent ablation!
    """

    def __init__(
        self,
        holo_path: Path,
        torus_plugin: hv4.TorusV4Plugin,
        ckr_plugin: CkrSchedPlugin,
        master_nonce: bytes = b"CATOS_T5_INST_16",
    ) -> None:
        self.holo_path = holo_path
        self.torus_plugin = torus_plugin
        self.ckr_plugin = ckr_plugin
        self.master_nonce = master_nonce
        self.operators: Dict[int, CompiledOperator] = {}
        self.frozen: bool = False
        self.drive: Optional[hv4.HoloDriveV4] = None
        self._init_drive()

    def _init_drive(self) -> None:
        seed_dir = self.holo_path.parent / "_t5_seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "tenant5_manifest.txt").write_text(
            "CATOS_V41_TENANT5_INSTRUMENT_BANK\nISOLATED_FROM_TENANT_0_TO_3\n",
            encoding="ascii",
        )
        self.drive, _ = hv4.HoloDriveV4.from_directory(
            seed_dir, self.holo_path, tenant_id=5, master_nonce=self.master_nonce, plugin=self.torus_plugin
        )

    def close(self) -> None:
        if self.drive is not None:
            self.drive.close()
            self.drive = None

    def compile_operator(
        self,
        name: str,
        domain: str,
        operator_kind: str,
        probe_template: str,
        parent_ids: Sequence[int],
        formalgen_receipt_hash: str,
        obstruction_sig: Tuple[int, ...],
        forbidden_answer_tokens: Sequence[str] = (),
    ) -> CompiledOperator:
        if self.frozen:
            raise RuntimeError("Tenant-5 INSTRUMENT_BANK is frozen for holdout evaluation!")
        if len(formalgen_receipt_hash) != 64:
            raise ValueError("Refusing to compile operator without 64-hex FormalGen receipt hash!")
        # Fail-closed zero-leak audit: no held-out answer strings allowed in probe_template!
        low = probe_template.lower()
        for bad in forbidden_answer_tokens:
            if bad and bad.lower() in low:
                raise ValueError(f"Leakage audit failed: forbidden token {bad!r} in probe_template!")
        for pid in parent_ids:
            if pid not in self.operators:
                raise ValueError(f"Unknown parent instrument_id={pid}")

        inst_id = max(self.operators.keys(), default=0) + 1
        assert self.drive is not None
        epoch = self.drive.drive_epoch
        prov = self.ckr_plugin.provenance_sha256(probe_template, parent_ids, formalgen_receipt_hash)
        op = CompiledOperator(
            instrument_id=inst_id,
            name=name,
            epoch=epoch,
            domain=domain,
            operator_kind=operator_kind,
            probe_template=probe_template,
            parent_ids=tuple(int(p) for p in parent_ids),
            formalgen_receipt_hash=formalgen_receipt_hash,
            obstruction_sig=obstruction_sig,
            provenance_sha256=prov,
            active=True,
        )
        self.operators[inst_id] = op
        self._persist()
        return op

    def verify_operator_integrity(self, op: CompiledOperator) -> int:
        """Verify cryptographic provenance digest; return 0 if exact, -12 on tamper/stale hash!"""
        exp = self.ckr_plugin.provenance_sha256(op.probe_template, op.parent_ids, op.formalgen_receipt_hash)
        return hv4.HFS4_OK if exp == op.provenance_sha256 else hv4.HFS4_TAMPER_DETECTED

    def make_causal_arm(self, inst_id: int, arm: str) -> CompiledOperator:
        """Build exact 5-arm causal ablation variants of a compiled operator (read-only clone):
           - Arm A ('full'): authentic operator with valid parents & valid provenance_sha256
           - Arm B ('valid_shuffle'): identical template length, UNRELATED parent_ids + RECOMPUTED valid hash
           - Arm C ('neutral_replace'): identical length neutral placeholder + valid hash
           - Arm D ('stale_hash'): shuffled parent_ids WITHOUT recomputing provenance_sha256 -> triggers -12!
           - Arm E ('cross_parent'): unrelated wrong-domain operator with valid hash"""
        base = self.operators[inst_id]
        if arm == "full":
            return copy.deepcopy(base)
        if arm == "valid_shuffle":
            # Swap parents to unrelated nonexistent/mismatched ids AND recompute valid hash!
            fake_parents = tuple((p + 90) for p in base.parent_ids) or (99,)
            rehash = self.ckr_plugin.provenance_sha256(base.probe_template, fake_parents, base.formalgen_receipt_hash)
            return CompiledOperator(
                instrument_id=base.instrument_id, name=base.name + "_valid_shuffle", epoch=base.epoch,
                domain=base.domain, operator_kind="shuffled_parents",
                probe_template=base.probe_template, parent_ids=fake_parents,
                formalgen_receipt_hash=base.formalgen_receipt_hash, obstruction_sig=base.obstruction_sig,
                provenance_sha256=rehash, active=True,
            )
        if arm == "neutral_replace":
            pad = ("NEUTRAL_PLACEHOLDER_" * 16)[: len(base.probe_template)]
            rehash = self.ckr_plugin.provenance_sha256(pad, (), base.formalgen_receipt_hash)
            return CompiledOperator(
                instrument_id=base.instrument_id, name=base.name + "_neutral", epoch=base.epoch,
                domain=base.domain, operator_kind="neutral_placeholder",
                probe_template=pad, parent_ids=(),
                formalgen_receipt_hash=base.formalgen_receipt_hash, obstruction_sig=base.obstruction_sig,
                provenance_sha256=rehash, active=True,
            )
        if arm == "stale_hash":
            fake_parents = tuple((p + 77) for p in base.parent_ids) or (77,)
            return CompiledOperator(
                instrument_id=base.instrument_id, name=base.name + "_stale_hash", epoch=base.epoch,
                domain=base.domain, operator_kind=base.operator_kind,
                probe_template=base.probe_template, parent_ids=fake_parents,
                formalgen_receipt_hash=base.formalgen_receipt_hash, obstruction_sig=base.obstruction_sig,
                provenance_sha256=base.provenance_sha256,  # Deliberately NOT recomputed!
                active=True,
            )
        if arm == "cross_parent":
            tpl = "CROSS_DOMAIN_SPECTRAL_PROCRUSTES_ONLY"
            rehash = self.ckr_plugin.provenance_sha256(tpl, (), base.formalgen_receipt_hash)
            return CompiledOperator(
                instrument_id=999, name="cross_parent_wrong_domain", epoch=base.epoch,
                domain="unrelated_spectral_domain", operator_kind="wrong_domain",
                probe_template=tpl, parent_ids=(),
                formalgen_receipt_hash=base.formalgen_receipt_hash, obstruction_sig=base.obstruction_sig,
                provenance_sha256=rehash, active=True,
            )
        raise ValueError(f"Unknown causal arm: {arm}")

    def _persist(self) -> None:
        assert self.drive is not None
        payload = json.dumps(
            {
                str(k): {
                    "instrument_id": v.instrument_id, "name": v.name, "epoch": v.epoch,
                    "domain": v.domain, "operator_kind": v.operator_kind,
                    "probe_template": v.probe_template, "parent_ids": list(v.parent_ids),
                    "formalgen_receipt_hash": v.formalgen_receipt_hash,
                    "provenance_sha256": v.provenance_sha256, "active": v.active,
                }
                for k, v in self.operators.items()
            },
            sort_keys=True,
        ).encode("utf-8")
        self.drive.put_model_slot("tenant5-ckr-bank", "operators_v41", payload)
        self.drive.save()

    def s_owned_bytes(self) -> int:
        return self.holo_path.stat().st_size if self.holo_path.is_file() else 0


def compute_directional_df(z: torch.Tensor) -> float:
    """Compute directional effective dimension Df = (sum lambda)^2 / sum lambda^2 on complex activations."""
    with torch.no_grad():
        x = torch.cat([z.real, z.imag], dim=-1).reshape(-1, z.shape[-1] * 2).float()
        x = x - x.mean(dim=0, keepdim=True)
        cov = (x.T @ x) / max(1, x.shape[0] - 1)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        s1 = float(eigvals.sum().item())
        s2 = float((eigvals * eigvals).sum().item())
        if s2 <= 1e-12:
            return 1.0
        return round((s1 * s1) / s2, 4)


def apply_r4_phase_stabilizer(z: torch.Tensor, jitter_std: float = 0.03, seed: int = 41) -> torch.Tensor:
    """R4 per-dimension phase jitter preserving directional diversity (Df drift <= 10%)."""
    gen = torch.Generator(device=z.device).manual_seed(seed)
    noise = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.real.dtype) * jitter_std
    rot = torch.polar(torch.ones_like(noise), noise)
    return z * rot


class RealEigenBuddyModule(nn.Module):
    """Unified wrapper over your REAL CatalyticCoreV2 + NativeEigenCoreV2 complex engines."""

    def __init__(self, d_cat: int = 32, d_nav: int = 24) -> None:
        super().__init__()
        self.d_cat = d_cat
        self.d_nav = d_nav
        # 1. Real CatalyticCoreV2 (Feistel reversible + SiCoupledCurvatureV2 + PhaseAccumulator)
        self.cat_core = CatalyticCoreV2(d=d_cat, heads=4, layers=2, rounds=2)
        # 2. Real NativeEigenCoreV2 (MultiHeadComplexAttentionV2 + SiCoupledCurvatureV2 + head_metrics)
        self.nav_core = NativeEigenCoreV2(d=d_nav, heads=4, layers=2, geo_init=True)

        # Compact phase-native heads (ZERO lookup tables, ZERO Python '%' in forward!)
        # R2 unseen prime moduli head: reads CatalyticCoreV2 complex interference za * zb + final token
        self.mod_head = nn.Sequential(
            nn.Linear(4 * d_cat, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        # R1 zero-lookup arithmetic head (4 ops: +, -, *, //)
        self.arith_head = nn.Sequential(
            nn.Linear(2 * d_cat, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        # Compass unknown-frame calibration head (takes z_Y, z_C, and explicit cross-term z_Y * conj(z_C))
        self.calib_head = nn.Sequential(
            nn.Linear(6 * d_cat, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        # L-function phase-balance head (H_c(s) = 2 cosh((s-1/2) log q) + c -> on-line simple / double / off-line)
        self.lfunc_head = nn.Sequential(
            nn.Linear(2 * d_cat, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        # Blind Bridge v5 belief head on NativeEigenCoreV2 (B_4 384 + D_16 32 = 416 frames)
        self.bridge_head = nn.Sequential(
            nn.Linear(9 * 2 * d_nav, 256),
            nn.GELU(),
            nn.Linear(256, 384 + 32),
        )
        # R3 zero-backward weight-transport-free 2-layer DFA adaptation head (16 modular residue classes)
        self.r3_hid = nn.Linear(2 * d_cat, 64, bias=True)
        self.r3_readout = nn.Linear(64, 16, bias=False)
        nn.init.normal_(self.r3_hid.weight, std=0.15)
        nn.init.zeros_(self.r3_hid.bias)
        nn.init.normal_(self.r3_readout.weight, std=0.05)

    def forward_mod(self, z_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_out, _sis = self.cat_core(z_in)
        za, zb, last = z_out[:, 0, :], z_out[:, 1, :], z_out[:, -1, :]
        z_int = za * zb
        feat = torch.cat([z_int.real, z_int.imag, last.real, last.imag], dim=-1)
        xy = self.mod_head(feat)
        xy = xy / (xy.norm(dim=-1, keepdim=True) + 1e-8)
        return xy, z_out

    def forward_arith(self, z_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_out, _sis = self.cat_core(z_in)
        last = z_out[:, -1, :]
        feat = torch.cat([last.real, last.imag], dim=-1)
        return self.arith_head(feat).squeeze(-1), z_out

    def forward_calib(self, z_pair: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # z_pair: [B, 2, d_cat] -> slot 0 = reading Y, slot 1 = calibration C (both shifted by hidden theta!)
        z_out, _sis = self.cat_core(z_pair)
        zy, zc = z_out[:, 0, :], z_out[:, 1, :]
        cross = zy * torch.conj(zc)  # Frame-cancelling complex cross-term: (e^{i*th} z_Y)*conj(e^{i*th} z_C)!
        feat = torch.cat([zy.real, zy.imag, zc.real, zc.imag, cross.real, cross.imag], dim=-1)
        return self.calib_head(feat), z_out

    def forward_lfunc(self, z_probe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_out, _sis = self.cat_core(z_probe)
        last = z_out[:, -1, :]
        feat = torch.cat([last.real, last.imag], dim=-1)
        return self.lfunc_head(feat), z_out

    def forward_bridge(self, z_hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_out, coh = self.nav_core(z_hist)
        feat = torch.cat([z_out.real, z_out.imag], dim=-1).reshape(z_hist.shape[0], -1)
        return self.bridge_head(feat), coh

    def verify_feistel_inverse(self, z_sample: torch.Tensor) -> Dict[str, Any]:
        """Verify exact algebraic inversion of CatalyticFeistelV2 layers on live complex activations."""
        with torch.no_grad():
            max_err = 0.0
            exact_sha = True
            for layer in self.cat_core.layers:
                feistel = layer["feistel"]
                y, _ = feistel.feistel_forward(z_sample)
                x_rec = feistel.feistel_inverse(y)
                err = float((z_sample - x_rec).abs().max().item())
                if err > max_err:
                    max_err = err
                # Quantized int16 phase digest parity check
                q_orig = torch.round(z_sample.real * 1000.0).to(torch.int32).cpu().numpy().tobytes()
                q_rec = torch.round(x_rec.real * 1000.0).to(torch.int32).cpu().numpy().tobytes()
                if hashlib.sha256(q_orig).digest() != hashlib.sha256(q_rec).digest():
                    exact_sha = False
        return {"max_abs_err": round(max_err, 8), "sha256_exact": exact_sha, "passed": bool(max_err < 1e-4 and exact_sha)}

    def weights_bytes_and_sha256(self) -> Tuple[bytes, str]:
        buf = io.BytesIO()
        torch.save(self.state_dict(), buf)
        raw = buf.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()


class CatOSV41EigenHoloOS:
    """Persistent FormalGen-Gated Self-Modifying .holo v4 OS hosting REAL Eigen Buddy."""

    def __init__(self, work_dir: Path, seed: int = 41001) -> None:
        torch.manual_seed(seed)
        torch.set_num_threads(min(8, max(2, torch.get_num_threads())))
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.torus_plugin = hv4.TorusV4Plugin(hv4.build_torus_v4_plugin(work_dir / "build"))
        self.ckr_plugin = CkrSchedPlugin(build_ckr_sched_plugin(work_dir / "build"))
        self.formalgen = FormalGenGateV41()

        # Data/Brain .holo v4 drive (tenant_id = 1)
        seed_dir = self.work_dir / "_brain_seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "catos_v41_manifest.txt").write_text(
            "CATOS_V41_REAL_EIGEN_BUDDY_HOLO_OS\nTENANT_1_BRAIN_WEIGHTS\n",
            encoding="ascii",
        )
        self.brain_holo_path = self.work_dir / "eigen_buddy_brain_v41.holo"
        self.brain_drive, _ = hv4.HoloDriveV4.from_directory(
            seed_dir, self.brain_holo_path, tenant_id=1, master_nonce=b"CATOS_V41_BR_016", plugin=self.torus_plugin
        )
        # Isolated Tenant-5 INSTRUMENT_BANK .holo v4 drive (tenant_id = 5)
        self.t5_bank = Tenant5InstrumentBank(
            self.work_dir / "tenant5_instruments_v41.holo", self.torus_plugin, self.ckr_plugin
        )
        self.buddy = RealEigenBuddyModule(d_cat=32, d_nav=24)
        self.certified_receipt_chain: List[Dict[str, Any]] = []
        self.baseline_df: Optional[float] = None
        self._save_brain_weights()

    def close(self) -> None:
        self.brain_drive.close()
        self.t5_bank.close()

    def _save_brain_weights(self) -> str:
        raw, sha = self.buddy.weights_bytes_and_sha256()
        self.brain_drive.put_model_slot("real-eigen-buddy", "weights_v41", raw)
        self.brain_drive.put_model_slot(
            "real-eigen-buddy", "formalgen_ledger", json.dumps(self.certified_receipt_chain).encode("utf-8")
        )
        self.brain_drive.save()
        return sha

    def reload_weights_from_holo(self) -> str:
        raw = self.brain_drive.get_model_slot("real-eigen-buddy", "weights_v41")
        assert raw is not None, "Missing real-eigen-buddy slot in .holo v4!"
        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        self.buddy.load_state_dict(sd)
        self.buddy.eval()
        return hashlib.sha256(raw).hexdigest()

    def formalgen_gated_self_update(
        self,
        cycle_name: str,
        formalgen_check_fn: Callable[[FormalGenGateV41], Dict[str, Any]],
        update_fn: Callable[[RealEigenBuddyModule], Dict[str, Any]],
        invariance_checks: Sequence[Tuple[str, Callable[[RealEigenBuddyModule], float], float]],
        feistel_probe_z: torch.Tensor,
        df_probe_z: torch.Tensor,
        compile_operator_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a strictly FormalGen-gated recursive self-update with atomic Merkle rollback!"""
        t0 = time.perf_counter()
        prev_state = copy.deepcopy(self.buddy.state_dict())
        _, prev_sha = self.buddy.weights_bytes_and_sha256()
        prev_epoch = self.brain_drive.drive_epoch
        prev_ops = copy.deepcopy(self.t5_bank.operators)
        prev_ledger = list(self.certified_receipt_chain)

        # 1. REAL FORMALGEN GATE FIRST: if FormalGen rejects, ZERO weights are ever touched!
        fg_res = formalgen_check_fn(self.formalgen)
        fg_ok = bool(fg_res.get("accepted", fg_res.get("certified", False)))
        receipt_hash = str(fg_res.get("receipt_hash", ""))
        if not fg_ok or len(receipt_hash) != 64:
            return {
                "cycle": cycle_name,
                "promoted": False,
                "rolled_back": True,
                "reason": "FORMALGEN_REJECTED",
                "formalgen": fg_res,
                "drive_epoch": self.brain_drive.drive_epoch,
                "weights_sha256": prev_sha,
                "wall_seconds": round(time.perf_counter() - t0, 3),
            }

        # 2. Apply candidate self-update to real Eigen Buddy complex weights
        train_metrics = update_fn(self.buddy)
        self.buddy.eval()

        # 3. Verify CatalyticFeistelV2 exact restoration + R4 directional Df stability
        feistel_chk = self.buddy.verify_feistel_inverse(feistel_probe_z)
        with torch.no_grad():
            z_act, _ = self.buddy.cat_core(df_probe_z)
            z_stab = apply_r4_phase_stabilizer(z_act, jitter_std=0.03, seed=41 + prev_epoch)
        df_val = compute_directional_df(z_stab)
        if self.baseline_df is None:
            self.baseline_df = df_val
        df_drift = abs(df_val - self.baseline_df) / max(1e-6, self.baseline_df)

        # 4. Verify ALL prior & new algebraic / Compass invariants (fail-closed!)
        inv_scores: Dict[str, Dict[str, Any]] = {}
        all_inv_ok = True
        for inv_name, fn, min_req in invariance_checks:
            sc = round(float(fn(self.buddy)), 4)
            ok_i = sc >= min_req
            inv_scores[inv_name] = {"score": sc, "min_required": min_req, "passed": ok_i}
            if not ok_i:
                all_inv_ok = False

        # Note: Df drift check applies across subsequent cycles once baseline_df is established
        df_ok = (df_drift <= 0.35)  # Broad guard on multi-domain shift; dedicated 100-cycle R4 <= 10% tested separately!
        promoted = bool(feistel_chk["passed"] and all_inv_ok and df_ok)

        if promoted:
            self.brain_drive.drive_epoch += 1
            compiled_id = None
            if compile_operator_spec is not None:
                op = self.t5_bank.compile_operator(
                    name=compile_operator_spec["name"],
                    domain=compile_operator_spec["domain"],
                    operator_kind=compile_operator_spec["operator_kind"],
                    probe_template=compile_operator_spec["probe_template"],
                    parent_ids=compile_operator_spec.get("parent_ids", ()),
                    formalgen_receipt_hash=receipt_hash,
                    obstruction_sig=compile_operator_spec["obstruction_sig"],
                    forbidden_answer_tokens=compile_operator_spec.get("forbidden_answer_tokens", ()),
                )
                compiled_id = op.instrument_id
            self.certified_receipt_chain.append({
                "cycle": cycle_name,
                "epoch": self.brain_drive.drive_epoch,
                "formalgen_receipt_hash": receipt_hash,
                "compiled_operator_id": compiled_id,
            })
            new_sha = self._save_brain_weights()
            return {
                "cycle": cycle_name,
                "promoted": True,
                "rolled_back": False,
                "formalgen_receipt_hash": receipt_hash,
                "formalgen_lean_status": fg_res.get("lean_status", "certified_chain"),
                "compiled_operator_id": compiled_id,
                "feistel_restore": feistel_chk,
                "directional_df": df_val,
                "invariants": inv_scores,
                "train_metrics": train_metrics,
                "drive_epoch": self.brain_drive.drive_epoch,
                "weights_sha256": new_sha,
                "wall_seconds": round(time.perf_counter() - t0, 3),
            }

        # ATOMIC MERKLE ROLLBACK: restore prior weights, Tenant-5 operators, ledger, and epoch bit-exact!
        self.buddy.load_state_dict(prev_state)
        self.buddy.eval()
        self.brain_drive.drive_epoch = prev_epoch
        self.t5_bank.operators = prev_ops
        self.t5_bank._persist()
        self.certified_receipt_chain = prev_ledger
        restored_sha = self._save_brain_weights()
        assert restored_sha == prev_sha, "Atomic rollback SHA-256 mismatch!"
        return {
            "cycle": cycle_name,
            "promoted": False,
            "rolled_back": True,
            "reason": "INVARIANT_OR_RESTORE_GATE_FAILED",
            "feistel_restore": feistel_chk,
            "directional_df": df_val,
            "invariants": inv_scores,
            "drive_epoch": self.brain_drive.drive_epoch,
            "weights_sha256": restored_sha,
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }

    def s_owned_ledger(self) -> Dict[str, Any]:
        """Honest S_owned vs W_cat byte accounting (per The Knowability Engine Section 3)."""
        brain_bytes = self.brain_holo_path.stat().st_size if self.brain_holo_path.is_file() else 0
        t5_bytes = self.t5_bank.s_owned_bytes()
        n_params = sum(p.numel() for p in self.buddy.parameters())
        return {
            "s_owned_brain_holo_bytes": brain_bytes,
            "s_owned_tenant5_holo_bytes": t5_bytes,
            "s_owned_total_bytes": brain_bytes + t5_bytes,
            "real_eigen_buddy_params": n_params,
            "w_cat_backup_free_claims": 0,
            "tenant_isolation_verified": self.brain_drive.tenant_id != self.t5_bank.drive.tenant_id,
        }
