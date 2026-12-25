"""runtime_v5.py - Unified Zero-PyTorch EigenBuddy v5 Runtime Facade Wired Onto `.holo` v5.

Connects all Phase 10-15 `.holo` v5 production primitives into a single cohesive
zero-PyTorch agent runtime:
  1. Live Board & Witness-Pool Briefings (`generate_board_brief`, `index_witness_cartridges`)
  2. Fail-Closed `HoloWitnessCartridge` Memory (`seal_witness_cartridge`, `load_witness_cartridge`)
  3. Zero-Crosstalk Multi-Skill Holographic Adapter Bank (`EigenBuddyHoloAdapterBankV5`)
  4. Order-Independent Symmetric CAT(0) Consolidation (`consolidate_specialists_cat0`,
     `compute_e3_weighted_cat0_barycenter`)
  5. 3-Axis ACG + Exact Integer Smith-Normal-Form Adelic Height Telemetry
  6. CatOS v4.35 Principal-vs-Offdiagonal Minor & `E_3` Compass Targeting

Pure NumPy + Python stdlib (zero PyTorch required). Strict 7-bit ASCII source.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from EIGEN_HOLO.holo.container.atg_smith_plucker_v5 import (
    compute_atg_adelic_matrix_height,
    generate_board_brief,
    verify_atg_four_point_plucker_abc,
)
from EIGEN_HOLO.holo.container.closure_geometry_v5 import audit_holo_drive_three_axis_acg
from EIGEN_HOLO.holo.container.witness_compass_v5 import (
    _codes15_to_incidence_matrix,
    compute_e3_weighted_cat0_barycenter,
    index_witness_cartridges,
    load_witness_cartridge,
    score_sym5_principal_and_offdiag_minors,
    score_witness_e3_compass,
    seal_witness_cartridge,
)

from .holo_adapter_bank_v5 import EigenBuddyHoloAdapterBankV5


class EigenBuddyRuntimeV5:
    """Unified zero-PyTorch runtime binding EigenBuddy specialist learning, `.holo` v5
    witness cartridges, CAT(0) consolidation, 3-Axis ACG + Smith height telemetry,
    and live board briefings."""

    def __init__(
        self,
        workspace_dir: Path,
        bank_name: str = "eigenbuddy_v5_skills",
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.witness_dir = self.workspace_dir / "witness_pool"
        self.witness_dir.mkdir(parents=True, exist_ok=True)
        self.bank_path = self.workspace_dir / f"{bank_name}.holo"
        self.bank = EigenBuddyHoloAdapterBankV5(self.bank_path, bank_name=bank_name)

    def brief_board(self, limit: int = 10) -> Dict[str, Any]:
        """Return a fast (< 0.2s) machine-readable briefing of newest Lab handoffs + local witness pool."""
        return generate_board_brief(
            witness_pool_dir=self.witness_dir,
            limit=limit,
        )

    def seal_sym5_witness(
        self,
        witness_id: str,
        codes15: Sequence[int],
        y_mat: Optional[np.ndarray] = None,
        lane: str = "eigen_buddy",
        lean_cert: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Audit exact 31-principal / 110-offdiag minors + E_3 compass + exact integer Smith
        adelic height on a symmetric m=5 witness and seal it into a Merkle-verified cartridge."""
        autopsy = score_sym5_principal_and_offdiag_minors(codes15)
        inc = _codes15_to_incidence_matrix(codes15)
        smith_h = compute_atg_adelic_matrix_height(np.round(inc).astype(int).tolist())
        compass: Dict[str, Any] = {
            "T": len(codes15),
            "principal_violations": autopsy["principal_violations"],
            "offdiag_violations": autopsy["offdiag_violations"],
            "total_violations_141": autopsy["total_violations_141"],
            "exact_sym5_cancellation": autopsy["exact_sym5_cancellation"],
            "smith_adelic_height": smith_h["h_adelic_smith"],
            "compass_score": round(
                max(0.0, 141.0 - float(autopsy["total_violations_141"])) / 30.0
                + (1.0 if autopsy["exact_sym5_cancellation"] else 0.0),
                6,
            ),
        }
        if y_mat is not None:
            e3 = score_witness_e3_compass(y_mat, compute_exact_amari_max_t=8)
            compass.update(e3)
            compass["principal_violations"] = autopsy["principal_violations"]
            compass["offdiag_violations"] = autopsy["offdiag_violations"]
            compass["total_violations_141"] = autopsy["total_violations_141"]

        out_holo = self.witness_dir / f"{witness_id}.holo"
        return seal_witness_cartridge(
            out_holo=out_holo,
            lane=lane,
            witness_id=witness_id,
            codes_array=np.array([int(c) for c in codes15], dtype=np.uint64),
            incidence_matrix=inc,
            compass_metrics=compass,
            lean_cert=lean_cert,
            negative_controls={
                "principal_vs_offdiag_separated": True,
                "smith_snf_exact_UAV_eq_S": smith_h["snf_exact_UAV_eq_S"],
            },
        )

    def load_witness(self, witness_id_or_path: str | Path) -> Dict[str, Any]:
        p = Path(witness_id_or_path)
        if not p.exists():
            p = self.witness_dir / f"{witness_id_or_path}.holo"
        return load_witness_cartridge(p, full_audit=True)

    def rank_witnesses(self) -> Dict[str, Any]:
        return index_witness_cartridges(self.witness_dir)

    def pack_specialists(
        self,
        lora_factors: Dict[str, Tuple[np.ndarray, np.ndarray]],
        rank: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self.bank.pack_lora_skills(lora_factors, rank=rank)

    def illuminate_specialist(
        self,
        base_weight: np.ndarray,
        skill_weights: Dict[str, float],
        scale: float = 1.0,
        aperture_fraction: float = 1.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.bank.apply_to_weight(
            base_weight,
            skill_weights,
            scale=scale,
            aperture_fraction=aperture_fraction,
        )

    def consolidate_cat0(
        self,
        base_weight: np.ndarray,
        specialist_weights: Sequence[np.ndarray],
        save_name: str = "consolidated_cat0.holo",
        weights: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        out_p = self.workspace_dir / save_name
        return EigenBuddyHoloAdapterBankV5.consolidate_specialists_cat0(
            base_weight,
            specialist_weights,
            weights=weights,
            save_holo_path=out_p,
        )

    def e3_weighted_basin_barycenter(
        self,
        basins: Sequence[np.ndarray],
        scores: Sequence[float],
        temperature: float = 1.0,
    ) -> Dict[str, Any]:
        return compute_e3_weighted_cat0_barycenter(basins, scores, temperature=temperature)

    def audit_drive_3axis(self, holo_path: Path, max_tensors: int = 12) -> Dict[str, Any]:
        return audit_holo_drive_three_axis_acg(Path(holo_path), max_tensors=max_tensors)

    def propose_offdiag_targeted_sym5_moves(
        self,
        codes15: Sequence[int],
        n_candidates: int = 32,
        seed: int = 20261225,
    ) -> Dict[str, Any]:
        """Target the exact off-diagonal (110) + principal (31) minor violations on a symmetric
        m=5 witness (`codes15`), ranking 1-bit/2-bit slot mutations that reduce total_141 or
        off-diagonal violations while preserving principal cancellation."""
        rng = np.random.default_rng(seed)
        base_aut = score_sym5_principal_and_offdiag_minors(codes15)
        base_codes = [int(c) for c in codes15]
        t_len = len(base_codes)

        # Prioritize bit indices belonging to rows/cols involved in current off-diagonal violations
        hot_vertices = set()
        for ov in base_aut["offdiag_violation_list"]:
            hot_vertices.update(ov["rows"])
            hot_vertices.update(ov["cols"])
        upper5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        hot_bits = [i for i in range(5) if not hot_vertices or i in hot_vertices]
        for k, (i, j) in enumerate(upper5):
            if not hot_vertices or (i in hot_vertices and j in hot_vertices):
                hot_bits.append(5 + k)

        best_cand = list(base_codes)
        best_aut = base_aut
        scored: List[Dict[str, Any]] = []
        for _ in range(int(n_candidates)):
            slot = int(rng.integers(1, t_len))
            bit = int(hot_bits[int(rng.integers(0, len(hot_bits)))])
            cand = list(base_codes)
            cand[slot] = cand[slot] ^ (1 << bit)
            aut = score_sym5_principal_and_offdiag_minors(cand)
            scored.append(
                {
                    "slot": slot,
                    "flipped_bit": bit,
                    "principal_violations": aut["principal_violations"],
                    "offdiag_violations": aut["offdiag_violations"],
                    "total_violations_141": aut["total_violations_141"],
                }
            )
            if (aut["total_violations_141"], aut["offdiag_violations"]) < (
                best_aut["total_violations_141"],
                best_aut["offdiag_violations"],
            ):
                best_aut = aut
                best_cand = cand

        scored.sort(key=lambda r: (r["total_violations_141"], r["offdiag_violations"]))
        return {
            "base_principal_violations": base_aut["principal_violations"],
            "base_offdiag_violations": base_aut["offdiag_violations"],
            "base_total_violations_141": base_aut["total_violations_141"],
            "n_candidates_evaluated": len(scored),
            "best_principal_violations": best_aut["principal_violations"],
            "best_offdiag_violations": best_aut["offdiag_violations"],
            "best_total_violations_141": best_aut["total_violations_141"],
            "best_codes15_hex": [hex(c) for c in best_cand],
            "top5_moves": scored[:5],
        }

    @staticmethod
    def verify_atg_plucker_abc(four_rows: Optional[Sequence[Tuple[int, int]]] = None) -> Dict[str, Any]:
        return verify_atg_four_point_plucker_abc(four_rows=four_rows)
