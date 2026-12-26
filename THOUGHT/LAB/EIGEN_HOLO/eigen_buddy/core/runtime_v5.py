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
from EIGEN_HOLO.holo.container.boundary_law_v5 import (
    audit_specialist_blind_two_channel,
    compile_literal_eigenbuddy_weights,
    load_and_verify_boundary_law_cartridge,
    seal_boundary_law_proof_cartridge,
)
from EIGEN_HOLO.holo.container.closure_geometry_v5 import audit_holo_drive_three_axis_acg
from EIGEN_HOLO.holo.container.compass_engine_v5 import (
    fit_zero_label_spectral_bridge,
    pack_cpws_blob,
    run_kauri_active_inquiry_audit,
    run_live_compass_closed_loop_code_controller,
    run_maple_double_centered_spectral_audit,
    run_phase27_compass_full_parity_suite,
    seal_compass_cartridge_v5,
)
from EIGEN_HOLO.holo.container.compass_primon_v5 import (
    compass_evaluate_state_q16,
    compass_score_probe_q16,
    run_compass_active_inquiry_loop,
    run_maple_zerolabel_calibration_audit,
    run_phase26_compass_primon_suite,
    run_primon_commit_before_challenge_audit,
    seal_primon_commitment_cartridge,
)
from EIGEN_HOLO.holo.container.compass_frontier_v5 import (
    run_bare_metal_qemu_compass_session_audit,
    run_depth3_autonomous_invention_audit,
    run_kauri_auto_oof_and_openset_audit,
    run_phase28_compass_frontier_audit,
    run_q34_consequence_inversion_audit,
)
from EIGEN_HOLO.holo.container.compass_os_v5 import (
    pack_drmr_dreamer_blob,
    run_bare_metal_qemu_catalytic_dreamer_audit,
    run_compass_multilora_grh_plate_audit,
    run_compass_os_suite,
    run_kauri_quantile_auto_oof_audit,
    run_rivals_depth3_signed_involution_audit,
    run_zero_anchor_alien_alignment_q34_audit,
    seal_drmr_dreamer_cartridge_v5,
)
from EIGEN_HOLO.holo.container.compass_convergence_v5 import (
    run_bare_metal_qemu_dream_steering_and_unscripted_belief_audit,
    run_catos_o2d_commutator_and_curved_bulk_audit,
    run_kinetic_cost_charged_higher_order_gate_audit,
    run_noisy_zero_anchor_gw_kauri_audit,
    run_phase30_convergence_suite,
    run_rivals_empirical_bayes_and_primon_gas_audit,
)
from EIGEN_HOLO.holo.container.compass_gap_closure_v5 import (
    classify_law_resolution_vs_contradiction,
    predict_shear_interchange_risk,
    run_phase31_gap_closure_suite,
    seal_lossless_reversible_vault_v5,
)
from EIGEN_HOLO.holo.container.compass_harvest_v5 import (
    certify_law_two_sided_interval,
    check_joint_single_world_consistency,
    evaluate_halfplane_polytope_repair_guard,
    run_phase32_compass_harvest_suite,
)
from EIGEN_HOLO.holo.container.field_lift_m_m_v5 import verify_track1_field_lift_obstruction_suite
from EIGEN_HOLO.holo.container.proof_v5 import generate_ed25519_keypair
from EIGEN_HOLO.holo.container.witness_compass_v5 import (
    _codes15_to_incidence_matrix,
    compute_e3_weighted_cat0_barycenter,
    compute_gate_then_barycenter_cat0,
    compute_support_normalized_cat0_barycenter,
    index_witness_cartridges,
    load_witness_cartridge,
    score_polynomial_unbiased_walsh_compass,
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
        self._boundary_law_cert: Optional[Dict[str, Any]] = None
        self._boundary_law_pubkey_pem: Optional[bytes] = None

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

    def seal_boundary_law_cartridge(
        self,
        filename: str = "boundary_law_v5_signed.holo",
        privkey_pem: Optional[bytes] = None,
        pubkey_pem: Optional[bytes] = None,
        run_lean: bool = True,
        n_mc: int = 30,
        n_f7_samples: int = 300_000,
    ) -> Dict[str, Any]:
        """Verify all 5 Track-3 Boundary-Crossing Laws (100/100 mandatory live Lean 4.37.1 + falsifiers),
        seal an Ed25519-signed Proof-Carrying `.holo` v5 Cartridge in this workspace,
        and load it fail-closed into the active EigenBuddy runtime."""
        if run_lean is not True:
            raise ValueError(
                "run_lean=False is forbidden: EigenBuddyRuntimeV5 requires live Lean 4.37.1 verification"
            )
        if privkey_pem is None or pubkey_pem is None:
            privkey_pem, pubkey_pem = generate_ed25519_keypair()
        out_p = self.workspace_dir / filename
        sealed = seal_boundary_law_proof_cartridge(
            out_holo=out_p,
            privkey_pem=privkey_pem,
            pubkey_pem=pubkey_pem,
            run_lean=True,
            n_mc=n_mc,
            n_f7_samples=n_f7_samples,
        )
        cert = self.load_boundary_law_cartridge(out_p, pubkey_pem)
        return {
            "ok": bool(sealed["ok"] and cert["ok"]),
            "cartridge_path": str(out_p),
            "pubkey_pem": pubkey_pem,
            "sealed": sealed,
            "cert": cert,
        }

    def load_boundary_law_cartridge(
        self,
        holo_path: Path,
        pubkey_pem: bytes,
    ) -> Dict[str, Any]:
        """Fail-closed load & Ed25519 + Merkle + Lean proof-bundle verification of a
        Track-3 Boundary-Crossing Law `.holo` v5 cartridge into this runtime."""
        cert = load_and_verify_boundary_law_cartridge(Path(holo_path), pubkey_pem)
        self._boundary_law_cert = cert
        self._boundary_law_pubkey_pem = pubkey_pem
        return cert

    def gate_action_by_boundary_law(
        self,
        action_kind: str,
        telemetry: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Fail-closed Track-3 -> Track-2 runtime policy gate enforcing all 5 certified
        Boundary-Crossing Laws on live EigenBuddy actions.

        Requires a verified Ed25519 Boundary-Law cartridge to be loaded first.
        Supported `action_kind` values:
          - `readout_parity_check` (Law I): blocks even/magnitude-only readouts when odd phase is required
          - `symmetry_metric_check` (Law II): blocks metric witnesses on 2-transitive groups (e.g. Grain)
          - `closure_synergy_check` (Law III): enforces parity-matched Q1 control & flags factored E_k traps
          - `height_channel_check` (Law IV): requires both entropy & Arakelov/SNF height channels
          - `merge_consolidation_check` (Law V): blocks sequential pairwise merges for K >= 3
        """
        cert = self._boundary_law_cert
        if (
            cert is None
            or cert.get("ok") is not True
            or cert.get("lean_verified") is not True
            or cert.get("lean_executed") is not True
            or int(cert.get("n_lean_theorems", 0)) < 100
        ):
            return {
                "allowed": False,
                "law": "PRECONDITION",
                "reason": "No Lean-verified Ed25519 Track-3 boundary-law cartridge loaded in runtime",
            }
        proof_id = str(cert.get("proof_id", ""))
        n_thm = int(cert.get("n_lean_theorems", 0))

        if action_kind == "readout_parity_check":
            if telemetry.get("requires_odd_phase", False) and telemetry.get("channel_is_even_only", False):
                return {
                    "allowed": False,
                    "law": "LAW_I_PARITY_OBSTRUCTION",
                    "theorem": "even_cannot_separate_antipodal",
                    "proof_id": proof_id,
                    "n_lean_theorems": n_thm,
                    "reason": "Even/magnitude-only readout cannot separate antipodal odd phase",
                }
            return {"allowed": True, "law": "LAW_I_PARITY_OBSTRUCTION", "proof_id": proof_id}

        if action_kind == "symmetry_metric_check":
            if telemetry.get("is_2_transitive", False) and telemetry.get("witness_is_metric_only", False):
                return {
                    "allowed": False,
                    "law": "LAW_II_FOUR_POINT_TAXONOMY",
                    "theorem": "grain_switchboard_invariant_pseudometric_zero_buneman",
                    "proof_id": proof_id,
                    "n_lean_theorems": n_thm,
                    "reason": "2-transitive invariant pseudometrics have identically zero Buneman defect",
                }
            return {"allowed": True, "law": "LAW_II_FOUR_POINT_TAXONOMY", "proof_id": proof_id}

        if action_kind == "closure_synergy_check":
            if not telemetry.get("parity_matched_Q1_checked", False):
                return {
                    "allowed": False,
                    "law": "LAW_III_CLOSURE_EXTREMALITY",
                    "theorem": "gibbs_kl_nonneg_exact",
                    "proof_id": proof_id,
                    "n_lean_theorems": n_thm,
                    "reason": "Unconditioned Omega comparison rejected; parity-matched Q1 control is mandatory",
                }
            if float(telemetry.get("G_geom_bits", 0.0)) < -1e-12:
                return {
                    "allowed": False,
                    "law": "LAW_III_CLOSURE_EXTREMALITY",
                    "theorem": "gibbs_kl_nonneg_exact",
                    "proof_id": proof_id,
                    "n_lean_theorems": n_thm,
                    "reason": "Negative G_geom violates universal discrete Gibbs/KL non-negativity",
                }
            if telemetry.get("requires_higher_order_Ek", False):
                if telemetry.get("is_factored_monomial", False):
                    return {
                        "allowed": False,
                        "law": "LAW_III_FACTORIZATION_EK_LAW",
                        "theorem": "mobius_cube_parity_exact_and_no_lower_order_model",
                        "proof_id": proof_id,
                        "n_lean_theorems": n_thm,
                        "reason": "Factored monomial traps on a split sub-variety with 0% top-order E_{d+1} synergy",
                    }
                rho_supp = telemetry.get("support_coverage_rho")
                e_top_bits = telemetry.get("E_top_bits")
                e2_frac = telemetry.get("E2_fraction")
                c_top = telemetry.get("C_top")
                if e2_frac is not None and float(e2_frac) >= 0.99:
                    return {
                        "allowed": False,
                        "law": "LAW_III_THREE_LAYER_FILTER",
                        "theorem": "three_layer_compass_exact_nullification_and_positivity",
                        "proof_id": proof_id,
                        "n_lean_theorems": n_thm,
                        "reason": f"Pure 2-body/LSB collapse rejected (E2_fraction={float(e2_frac):.4f} >= 0.99)",
                    }
                if rho_supp is not None and float(rho_supp) < 0.6 and (
                    e_top_bits is None or float(e_top_bits) <= 1e-9
                ):
                    return {
                        "allowed": False,
                        "law": "LAW_III_SUPPORT_HOLE_INFLATION",
                        "theorem": "support_hole_strict_inflation_when_M_lt_C",
                        "proof_id": proof_id,
                        "n_lean_theorems": n_thm,
                        "reason": (
                            f"Support-hole G_geom spoofing rejected (rho_supp={float(rho_supp):.4f} < 0.6 "
                            f"with zero top-shell synergy)"
                        ),
                    }
                if c_top is not None and float(c_top) <= 1e-12:
                    return {
                        "allowed": False,
                        "law": "LAW_III_THREE_LAYER_FILTER",
                        "theorem": "three_layer_compass_exact_nullification_and_positivity",
                        "proof_id": proof_id,
                        "n_lean_theorems": n_thm,
                        "reason": "Zero 3-layer support-normalized top-shell score (C_top <= 0) rejected",
                    }
            return {"allowed": True, "law": "LAW_III_CLOSURE_EXTREMALITY", "proof_id": proof_id}

        if action_kind == "height_channel_check":
            if not (telemetry.get("has_entropy_channel", False) and telemetry.get("has_height_channel", False)):
                return {
                    "allowed": False,
                    "law": "LAW_IV_ENTROPY_HEIGHT_NONCOLLAPSE",
                    "theorem": "homogeneity_degree2_vs_degree1_noncollapse",
                    "proof_id": proof_id,
                    "n_lean_theorems": n_thm,
                    "reason": "Single-channel entropy collapse rejected; both entropy (deg 2) and SNF/Arakelov height (scale-invariant) required",
                }
            return {"allowed": True, "law": "LAW_IV_ENTROPY_HEIGHT_NONCOLLAPSE", "proof_id": proof_id}

        if action_kind == "merge_consolidation_check":
            k_spec = int(telemetry.get("k_specialists", 0))
            mode = str(telemetry.get("merge_mode", ""))
            if k_spec >= 3 and mode != "cat0_barycenter":
                return {
                    "allowed": False,
                    "law": "LAW_V_CAT0_BARYCENTER",
                    "theorem": "vector_barycenter_strictly_unique_any_K_any_D",
                    "proof_id": proof_id,
                    "n_lean_theorems": n_thm,
                    "reason": f"Non-associative {mode!r} merge rejected for K={k_spec} >= 3; symmetric CAT(0) barycenter required",
                }
            return {"allowed": True, "law": "LAW_V_CAT0_BARYCENTER", "proof_id": proof_id}

        return {
            "allowed": False,
            "law": "UNKNOWN_ACTION_KIND",
            "reason": f"Unsupported boundary-law gate action_kind: {action_kind!r}",
        }

    def consolidate_cat0_gate_then_barycenter(
        self,
        base_weight: np.ndarray,
        specialist_weights: Sequence[np.ndarray],
        gate_scores: Sequence[float],
        fallback_scores: Optional[Sequence[float]] = None,
        mode: str = "gate_then_barycenter",
        save_name: str = "consolidated_cat0_gated.holo",
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Enforce Law V + Theorems 55-57 (Cauchy-Schwarz minimax Gate-then-Barycenter
        & exact zero-drift decoy rejection) via the loaded Ed25519 Boundary-Law cartridge."""
        decision = self.gate_action_by_boundary_law(
            "merge_consolidation_check",
            {"k_specialists": len(specialist_weights), "merge_mode": "cat0_barycenter"},
        )
        if not decision["allowed"]:
            raise ValueError(f"Certified Gate-then-Barycenter CAT(0) consolidation blocked: {decision['reason']}")
        b_res = compute_gate_then_barycenter_cat0(
            specialist_weights,
            primary_scores=gate_scores,
            fallback_scores=fallback_scores,
            mode=mode,
        )
        merged, meta = self.consolidate_cat0(
            base_weight=base_weight,
            specialist_weights=specialist_weights,
            save_name=save_name,
            weights=b_res["weights"],
        )
        meta["boundary_law_gate"] = decision
        meta["gate_then_barycenter"] = {
            "mode": b_res["mode"],
            "weight_source": b_res["weight_source"],
            "weights": b_res["weights"],
            "n_survivors": b_res["n_survivors"],
            "n_decoys_zeroed": b_res["n_decoys_zeroed"],
            "active_indices": b_res["active_indices"],
            "cauchy_schwarz_variance_factor": b_res["cauchy_schwarz_variance_factor"],
            "theorem": "gate_then_barycenter_minimax_and_zero_decoy_drift",
        }
        return merged, meta

    @staticmethod
    def compile_literal_weights(
        mod_p: int = 11,
        parity_bits: int = 4,
        kv_dim: int = 16,
    ) -> Dict[str, Any]:
        """Compile exact algorithmic/memory circuits directly into literal weight matrices (0 grad steps)."""
        return compile_literal_eigenbuddy_weights(mod_p=mod_p, parity_bits=parity_bits, kv_dim=kv_dim)

    @staticmethod
    def audit_specialist_blind(
        w: np.ndarray,
        b: float,
        x_cal_phi: np.ndarray,
        feat_orders: Sequence[int],
    ) -> Dict[str, Any]:
        """Blind Two-Channel (Law III Unbiased Walsh x Law IV Height) specialist gate (zero test labels)."""
        return audit_specialist_blind_two_channel(w, b, x_cal_phi, feat_orders)

    @staticmethod
    def score_high_t_polynomial_compass(
        y_mat: np.ndarray,
        max_order: int = 4,
        exact_population: bool = False,
    ) -> Dict[str, Any]:
        """Table-free polynomial-time unbiased Walsh + F_2-rank + Renyi-2 compass for arbitrary T."""
        return score_polynomial_unbiased_walsh_compass(
            y_mat, max_order=max_order, exact_population=exact_population
        )

    @staticmethod
    def audit_track1_field_lifts(
        n_m6_samples: int = 4096,
        seed: int = 20261225,
    ) -> Dict[str, Any]:
        """Zero-PyTorch Track-1 audit of M_2(F_4) 9/10, M_2(F_8) 21/22 dual, and Frob-linearized obstruction."""
        return verify_track1_field_lift_obstruction_suite(
            n_m6_samples=n_m6_samples,
            seed=seed,
            include_live_frob_ranks=True,
        )

    def consolidate_cat0_top_shell_weighted(
        self,
        base_weight: np.ndarray,
        specialist_weights: Sequence[np.ndarray],
        top_shell_scores: Sequence[float],
        fallback_scores: Optional[Sequence[float]] = None,
        save_name: str = "consolidated_cat0_top_shell.holo",
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Enforce Law V + Theorems 53-54 (weighted CAT(0) optimality & exact zero-drift
        decoy rejection) via proportional 3-layer top-shell score weighting.

        Every decoy specialist with `C_top == 0` receives EXACT weight `0.0` (zero drift).
        """
        decision = self.gate_action_by_boundary_law(
            "merge_consolidation_check",
            {"k_specialists": len(specialist_weights), "merge_mode": "cat0_barycenter"},
        )
        if not decision["allowed"]:
            raise ValueError(f"Certified top-shell CAT(0) consolidation blocked: {decision['reason']}")
        b_res = compute_support_normalized_cat0_barycenter(
            specialist_weights,
            primary_scores=top_shell_scores,
            fallback_scores=fallback_scores,
        )
        merged, meta = self.consolidate_cat0(
            base_weight=base_weight,
            specialist_weights=specialist_weights,
            save_name=save_name,
            weights=b_res["weights"],
        )
        meta["boundary_law_gate"] = decision
        meta["top_shell_weighting"] = {
            "weight_source": b_res["weight_source"],
            "weights": b_res["weights"],
            "n_decoys_zeroed": b_res["n_decoys_zeroed"],
            "active_indices": b_res["active_indices"],
            "theorem": "zero_weight_decoy_exact_zero_barycenter_drift",
        }
        return merged, meta

    def consolidate_cat0_certified(
        self,
        base_weight: np.ndarray,
        specialist_weights: Sequence[np.ndarray],
        save_name: str = "consolidated_cat0_certified.holo",
        weights: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Enforce Law V via the loaded Ed25519 Boundary-Law cartridge before executing
        symmetric CAT(0) specialist consolidation."""
        decision = self.gate_action_by_boundary_law(
            "merge_consolidation_check",
            {"k_specialists": len(specialist_weights), "merge_mode": "cat0_barycenter"},
        )
        if not decision["allowed"]:
            raise ValueError(f"Certified CAT(0) consolidation blocked: {decision['reason']}")
        merged, meta = self.consolidate_cat0(
            base_weight=base_weight,
            specialist_weights=specialist_weights,
            save_name=save_name,
            weights=weights,
        )
        meta["boundary_law_gate"] = decision
        return merged, meta

    @staticmethod
    def compass_evaluate_state(
        alive: Sequence[int],
        best_action: Sequence[int],
        best_log2p_q16: Sequence[int],
        runnerup_log2p_q16: Sequence[int],
        sigma_delta_q16: int,
        w_other_q16: int,
        unchecked_conv: int = 0,
        pages_contradict: int = 0,
        can_probe: int = 1,
    ) -> Dict[str, Any]:
        """Exact zero-float Q16 Compass Epistemic Kernel (0-bit parity with bare-metal QEMU)."""
        return compass_evaluate_state_q16(
            alive=alive,
            best_action=best_action,
            best_log2p_q16=best_log2p_q16,
            runnerup_log2p_q16=runnerup_log2p_q16,
            sigma_delta_q16=sigma_delta_q16,
            w_other_q16=w_other_q16,
            unchecked_conv=unchecked_conv,
            pages_contradict=pages_contradict,
            can_probe=can_probe,
        )

    @staticmethod
    def compass_score_probe(
        alive: Sequence[int],
        pi_q16: Sequence[int],
        action_dist_q16: Sequence[Sequence[int]],
        p_c_q16: Sequence[int],
        p_e_q16: Sequence[int],
        p_n_q16: Sequence[int],
        relevant: int = 1,
        causes_conflict: int = 0,
        gamma_q16: int = 32768,
        eps_ev_q16: int = 3277,
    ) -> Dict[str, Any]:
        """Exact zero-float Q16 decoupled EG(p) + Delta_D(p) Compass probe scorer."""
        return compass_score_probe_q16(
            alive=alive,
            pi_q16=pi_q16,
            action_dist_q16=action_dist_q16,
            p_c_q16=p_c_q16,
            p_e_q16=p_e_q16,
            p_n_q16=p_n_q16,
            relevant=relevant,
            causes_conflict=causes_conflict,
            gamma_q16=gamma_q16,
            eps_ev_q16=eps_ev_q16,
        )

    @staticmethod
    def compass_run_active_inquiry() -> Dict[str, Any]:
        """Run the full Q16 Compass active-inquiry safety & probe-selection verification loop."""
        return run_compass_active_inquiry_loop()

    @staticmethod
    def audit_maple_zerolabel(maple_dir: Optional[Path] = None, seed: int = 20261226) -> Dict[str, Any]:
        """Run Maple zero-label cross-frame LOO calibration, Law III synergy, and chance controls."""
        return run_maple_zerolabel_calibration_audit(maple_dir=maple_dir, seed=seed)

    @staticmethod
    def audit_primon_commit_before_challenge(
        inventory_dir: Optional[Path] = None,
        seed: int = 20261226,
    ) -> Dict[str, Any]:
        """Run Primon outside_inventory verification and commit-before-challenge oldspace bound."""
        return run_primon_commit_before_challenge_audit(inventory_dir=inventory_dir, seed=seed)

    def seal_primon_commitment(
        self,
        coeffs_mod_p: Sequence[int],
        filename: str = "primon_commit_v5.holo",
        privkey_pem: Optional[bytes] = None,
        archive_sha256_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """Seal an Ed25519-signed Primon PMCM commitment `.holo` v5 cartridge before challenge draw."""
        if privkey_pem is None:
            privkey_pem, _pub = generate_ed25519_keypair()
        out_p = self.workspace_dir / filename
        return seal_primon_commitment_cartridge(
            out_path=out_p,
            coeffs_mod_p=coeffs_mod_p,
            private_key_pem=privkey_pem,
            archive_sha256_bytes=archive_sha256_bytes,
        )

    @staticmethod
    def run_compass_primon_suite(seed: int = 20261226) -> Dict[str, Any]:
        """Run all three Phase-26 Compass & Primon Resurgence pillars end-to-end."""
        return run_phase26_compass_primon_suite(seed=seed)

    @staticmethod
    def audit_maple_spectral_double_centered(
        maple_dir: Optional[Path] = None,
        alpha: float = -0.25,
    ) -> Dict[str, Any]:
        """Run Phase-27 consistent 8-fold anchor-OOF spectral double-centered Maple audit."""
        return run_maple_double_centered_spectral_audit(maple_dir=maple_dir, alpha=alpha)

    @staticmethod
    def audit_kauri_sigma_orth_mi(
        maple_dir: Optional[Path] = None,
        include_controls: bool = True,
    ) -> Dict[str, Any]:
        """Run Phase-27 zero-receiver-label Sigma-orthogonal Compass MI active-inquiry Kauri audit."""
        return run_kauri_active_inquiry_audit(maple_dir=maple_dir, include_controls=include_controls)

    @staticmethod
    def run_compass_closed_loop_code_controller(
        max_train_tokens: int = 3000,
        max_eval_tokens: int = 1024,
    ) -> Dict[str, Any]:
        """Run Phase-27 live closed-loop Q16 Compass controller over M=3 real code worlds."""
        return run_live_compass_closed_loop_code_controller(
            max_train_tokens=max_train_tokens,
            max_eval_tokens=max_eval_tokens,
        )

    def seal_compass_cartridge(
        self,
        cpws_blob: bytes,
        filename: str = "compass_cpws_v5.holo",
        privkey_pem: Optional[bytes] = None,
        transcript_notes: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Seal a binary HFS5 CompassCartridgeV5 (CPWS + ED25 + 4K dirty tape + SPC) for QEMU boot."""
        if privkey_pem is None:
            privkey_pem, _pub = generate_ed25519_keypair()
        return seal_compass_cartridge_v5(
            out_path=self.workspace_dir / filename,
            cpws_blob=cpws_blob,
            private_key_pem=privkey_pem,
            transcript_notes=transcript_notes,
        )

    @staticmethod
    def run_compass_full_parity_suite(include_kauri: bool = True) -> Dict[str, Any]:
        """Run all Phase-27 Compass Full-Parity benchmarks end-to-end (zero PyTorch)."""
        return run_phase27_compass_full_parity_suite(include_kauri=include_kauri)

    def run_compass_frontier_suite(self, include_kauri: bool = True) -> Dict[str, Any]:
        """Run Phase-28 Compass Frontier pillars (QEMU multi-turn session, Kauri auto-OOF + open-set,
        Depth-3/4 autonomous invention, and Q34 consequence inversion) with ZERO PyTorch."""
        return run_phase28_compass_frontier_audit(
            self.workspace_dir / "compass_frontier_qemu",
            include_kauri=include_kauri,
        )

    def seal_drmr_dreamer_cartridge(
        self,
        rq16_blobs: Sequence[bytes],
        filename: str = "catalytic_dreamer_v5.holo",
        rollback_k: int = 3,
        privkey_pem: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """Seal an Ed25519-signed HFS5 DRMR Catalytic Dreamer cartridge for bare-metal QEMU."""
        if privkey_pem is None:
            privkey_pem, _pub = generate_ed25519_keypair()
        drmr_blob = pack_drmr_dreamer_blob(rq16_blobs, rollback_k=rollback_k)
        return seal_drmr_dreamer_cartridge_v5(
            drmr_blob=drmr_blob,
            out_path=self.workspace_dir / filename,
            priv_pem=privkey_pem,
        )

    def run_compass_os_suite(self, include_kauri: bool = True) -> Dict[str, Any]:
        """Run all four Phase-29 Unified Compass OS Step-Changes with ZERO PyTorch."""
        return run_compass_os_suite(
            self.workspace_dir / "compass_os_v5",
            include_kauri=include_kauri,
        )

    def run_compass_convergence_suite(self, include_kauri: bool = True) -> Dict[str, Any]:
        """Run all five Phase-30 Cross-Lane Compass Convergence pillars with ZERO PyTorch."""
        return run_phase30_convergence_suite(
            self.workspace_dir / "compass_convergence_v5",
            include_kauri=include_kauri,
        )

    def run_compass_gap_closure_suite(self, include_kauri: bool = True) -> Dict[str, Any]:
        """Run all five Phase-31 Compass Gap-Closure audits with ZERO PyTorch and ZERO SciPy."""
        return run_phase31_gap_closure_suite(
            self.workspace_dir / "compass_gap_closure_v5",
            include_kauri=include_kauri,
        )

    def seal_lossless_reversible_vault(
        self,
        shear_weights: Dict[str, np.ndarray],
        filename: str = "lossless_reversible_vault_v5.holo",
        allow_lossy_fp32_cast: bool = False,
    ) -> Dict[str, Any]:
        """Seal a fail-closed lossless FP64/int32 reversible Q16 shear vault in `.holo` v5."""
        return seal_lossless_reversible_vault_v5(
            self.workspace_dir / filename,
            shear_weights=shear_weights,
            allow_lossy_fp32_cast=allow_lossy_fp32_cast,
        )

    @staticmethod
    def classify_resolution_vs_contradiction(
        residual: float,
        law_tol: float,
        transport_noise_bound: float,
    ) -> str:
        """3-way Compass gate separating ACCEPT_LAW, ABSTAIN_INSUFFICIENT_RESOLUTION, and REJECT_CONTRADICTION."""
        return classify_law_resolution_vs_contradiction(
            residual=residual,
            law_tol=law_tol,
            transport_noise_bound=transport_noise_bound,
        )

    def run_compass_harvest_suite(self) -> Dict[str, Any]:
        """Run all four Phase-32 Compass Harvest & Primon Interval Certification pillars (ZERO PyTorch)."""
        return run_phase32_compass_harvest_suite(self.workspace_dir / "compass_harvest_v5")

    @staticmethod
    def certify_law_two_sided(
        measured_y: float,
        law_tol: float,
        error_bound: float,
    ) -> Dict[str, Any]:
        """Strict two-sided interval certification gate (`PRIMONSWARM-20261226042409`)."""
        return certify_law_two_sided_interval(
            measured_y=measured_y,
            law_tol=law_tol,
            error_bound=error_bound,
        )

    @staticmethod
    def check_joint_consistency(world_step_ok: Sequence[Sequence[bool]]) -> Dict[str, Any]:
        """Reusable `redial` (092) joint single-world consistency open-set gate."""
        return check_joint_single_world_consistency(world_step_ok)

    @staticmethod
    def evaluate_halfplane_repair_guard(
        a_int: np.ndarray,
        w_target_f64: np.ndarray,
        w_current: np.ndarray,
        patch_coords: Sequence[Tuple[int, int]],
    ) -> Dict[str, Any]:
        """Signed half-plane polytope repair guard (`phase_slabs` 101/102) for reversible Q16 shears."""
        return evaluate_halfplane_polytope_repair_guard(
            a_int=a_int,
            w_target_f64=w_target_f64,
            w_current=w_current,
            patch_coords=patch_coords,
        )
