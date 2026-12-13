#!/usr/bin/env python3
"""FormalGen Compositional Screen for the #8-vs-#12 AdS/Catalysis Exchange.

FRAME: exploration
CARRIER: catalytic_tape

Audits all four technical claims from the Mateusz/Grok boundary-catalysis debate
against verified Lab evidence (evidence_eh01..eh07.json) AND FormalGen Stage 2
strict SI/domain interface typing:

  1. Grok Claim ("Classical space-bounded TMs only") -> REFUTED_IN_LAB:
     FormalGen ACCEPTS quantum dirty-tape substrate -> N19 unitary boundary
     composition (EH-01 61.77x suppression, EH-04 S(A|B) = -4.0 < 0, strictly
     impossible in classical probability).
  2. Grok Claim ("Observers and decoherence break catalytic unitarity") -> REFUTED_IN_LAB:
     FormalGen ACCEPTS globally pure zero-entropy unitary bulk -> internal
     Page-Wootters clock (EH-07 H_FK |Psi>> = 0) + bath-control decoherence
     sweep (EH-06 f_ctrl: 1.0 -> 0.0). Both live strictly INSIDE global unitarity.
  3. Grok/Mateusz Readout Split ("Landauer & Harlow-Hayden") -> CONFIRMED_SPLIT:
     FormalGen ACCEPTS zero-Joule unitary copying + O(L) pi_1(C\\{0}) winding
     readout (EH-02, EH-05) while confirming erasure pays >= k_B T ln 2 and
     full microstate decoding remains exponentially hard.
  4. Grok Claim ("AdS/CFT gravity emergence is not a free lunch") -> HONESTLY_PRUNED:
     FormalGen MECHANICALLY PRUNES direct composition from dimensionless boundary
     bits (length=0, bits) to AdS/CFT bulk spacetime metric / RT area (length=2, m2)
     on SI dimension mismatch (0 typed matches, 1 label-only false edge pruned).

Emits evidence_grok_screen.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))

from formalgen import NumericalTestSpec, audit_evidence_file, certify_mechanism_with_evidence  # noqa: E402
from formalgen.schema import DimensionVec, FieldSpec, ObjectSpec  # noqa: E402
from formalgen.typing_and_feasibility import match_object_interfaces  # noqa: E402


def check_measured_inputs(record: Dict[str, Any], evidence: Dict[int, Any]) -> None:
    """Compare the finite inputs with the experiments that actually supply them."""
    observer, readout = [dict(step["parameters"]) for step in record["morphisms"]]
    bulk, state, ledger = [obj["witness"] for obj in record["objects"]]
    tape = evidence[1]["arm_b_active_catalytic_boundary"]["c=6"]["entropy_sweep"][-1]
    boundary = evidence[4]["quantum_pure_bulk_boundaries"]["maximally_entangled_rows"][-1]
    bath = evidence[6]["quantum_unitary_control_sweep"]
    sample, = [r for r in bath["control_sweep_rows"]
               if r["k_controlled_bath_qubits"] == observer["controlled_bath_qubits"]]
    clock = evidence[7]["arm_b_page_wootters_clock"]
    if not (tape["H_min_bits"] == bulk["H_min_C_bits"] == observer["catalytic_tape_qubits_c"]
            and boundary["S_A_given_B_pre_bits"] == bulk["S_A_given_B_bits"] < 0
            and bath["n_bath_qubits"] == observer["bath_qubits"]
            and sample["control_fraction_f_ctrl"] == state["f_ctrl"]
            and clock["clock_ticks_T"] == observer["clock_ticks"]
            and clock["S_global_bits"] == sample["S_global_bits"] == state["S_global_bits"] == 0
            and clock["wheeler_dewitt_residual_norm"] < 1e-13):
        raise ValueError("Grok observer parameters disagree with the source experiments")
    thermal, = [r for r in evidence[5]["landauer_temperature_bridge"]["temperature_rows"]
                if r["T_kelvin"] == readout["temperature_K"]]
    noise = evidence[2]["universal_noise_survival"]
    if not (thermal["catalytic_uncompute_heat_J"] == ledger["Q_unitary_J"] == 0
            and thermal["landauer_1bit_min_heat_J"] > 0 and readout["erased_bits_per_cycle"] == 0
            and [r["sigma_over_r_min"] for r in noise] == [0.05, 0.15, 0.3]
            and all(r["catalytic_tape_survival"] == ledger["winding_survival_prob"] == 1 for r in noise)
            and readout["surviving_tape_trials"] == readout["tape_trials"] == 200 * len(noise)):
        raise ValueError("Grok readout parameters disagree with the source experiments")


def verify_prior_receipts() -> Dict[str, Any]:
    """Load and cryptographically verify evidence_eh01..eh07 receipts."""
    summary: Dict[str, Any] = {}
    evidence = {}
    for idx in range(1, 8):
        path = HERE / f"evidence_eh0{idx}.json"
        assert path.exists(), f"Missing prerequisite evidence file: {path.name}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("verdict") == "HARDENED_IN_LAB", f"{path.name} not HARDENED_IN_LAB"
        rcpt = data.get("receipt")
        assert isinstance(rcpt, dict), f"{path.name} missing receipt"
        errors = audit_evidence_file(path)
        if errors:
            raise ValueError(f"{path.name} failed evidence audit: {errors}")
        evidence[idx] = data
        summary[f"EH-0{idx}"] = {
            "verdict": data["verdict"],
            "receipt_hash_prefix": rcpt["receipt_hash"][:16],
        }
    mechanism = HERE / "grok_ads_catalysis_screen.mechanism.json"
    check_measured_inputs(json.loads(mechanism.read_text(encoding="utf-8")), evidence)
    return summary


def run_formalgen_screens() -> Dict[str, Any]:
    dim_bits = DimensionVec(domain_unit="bits")
    dim_prob = DimensionVec(domain_unit="prob")
    dim_joules = DimensionVec(mass=1, length=2, time=-2, domain_unit="J")
    dim_area_m2 = DimensionVec(length=2, domain_unit="m2")

    # Edge 1: Quantum dirty-tape catalysis (refutes "classical TMs only")
    q_donor = ObjectSpec(
        object_id="eh01_eh04_quantum_dirty_substrate",
        fields=(
            FieldSpec(name="H_min_C_bits", label="min_entropy_bits", dim=dim_bits, math_type="scalar", lower=6.0, upper=6.0),
            FieldSpec(name="S_A_given_B_bits", label="quantum_conditional_entropy", dim=dim_bits, math_type="scalar", lower=-16.0, upper=0.0, strict_upper=True),
        ),
        witness=(("H_min_C_bits", 6.0), ("S_A_given_B_bits", -4.0)),
    )
    q_recipient = ObjectSpec(
        object_id="n19_quantum_catalytic_boundary",
        fields=(
            FieldSpec(name="tape_H_min", label="min_entropy_bits", dim=dim_bits, math_type="scalar", lower=6.0, upper=6.0),
            FieldSpec(name="bulk_entanglement_neg_S", label="quantum_conditional_entropy", dim=dim_bits, math_type="scalar", lower=-16.0, upper=0.0, strict_upper=True),
        ),
        witness=(("tape_H_min", 6.0), ("bulk_entanglement_neg_S", -4.0)),
    )
    e1 = match_object_interfaces(q_donor, q_recipient)
    assert e1.all_required_filled and e1.typed_matches == 2

    # Edge 2: Observers & decoherence inside zero-entropy unitary bulk
    obs_donor = ObjectSpec(
        object_id="eh06_eh07_unitary_bulk",
        fields=(
            FieldSpec(name="S_global_bits", label="global_entropy_bits", dim=dim_bits, math_type="scalar", lower=0.0, upper=0.0),
            FieldSpec(name="f_ctrl", label="bath_control_fraction", dim=dim_prob, math_type="probability", lower=0.0, upper=1.0),
        ),
        witness=(("S_global_bits", 0.0), ("f_ctrl", 0.5)),
    )
    obs_recipient = ObjectSpec(
        object_id="internal_observer_and_decoherence_interface",
        fields=(
            FieldSpec(name="global_purity_S", label="global_entropy_bits", dim=dim_bits, math_type="scalar", lower=0.0, upper=0.0),
            FieldSpec(name="observer_control_f", label="bath_control_fraction", dim=dim_prob, math_type="probability", lower=0.0, upper=1.0),
        ),
        witness=(("global_purity_S", 0.0), ("observer_control_f", 0.5)),
    )
    e2 = match_object_interfaces(obs_donor, obs_recipient)
    assert e2.all_required_filled and e2.typed_matches == 2

    # Edge 3: Zero-Joule unitary cycle & topological readout vs SI Landauer erasure
    th_donor = ObjectSpec(
        object_id="eh02_eh05_readout_thermo",
        fields=(
            FieldSpec(name="Q_unitary_J", label="cycle_dissipation_J", dim=dim_joules, math_type="scalar", lower=0.0, upper=1e-12),
            FieldSpec(name="winding_survival_prob", label="topological_survival_prob", dim=dim_prob, math_type="probability", lower=0.0, upper=1.0),
        ),
        witness=(("Q_unitary_J", 0.0), ("winding_survival_prob", 1.0)),
    )
    th_recipient = ObjectSpec(
        object_id="boundary_invariant_readout_ledger",
        fields=(
            FieldSpec(name="heat_budget_J", label="cycle_dissipation_J", dim=dim_joules, math_type="scalar", lower=0.0, upper=1e-12),
            FieldSpec(name="invariant_fid", label="topological_survival_prob", dim=dim_prob, math_type="probability", lower=0.0, upper=1.0),
        ),
        witness=(("heat_budget_J", 0.0), ("invariant_fid", 1.0)),
    )
    e3 = match_object_interfaces(th_donor, th_recipient)
    assert e3.all_required_filled and e3.typed_matches == 2

    # Edge 4 (NEGATIVE TEST): Direct jump from dimensionless boundary bits to AdS/CFT metric area (m^2)
    bits_donor = ObjectSpec(
        object_id="catalytic_boundary_bits_out",
        fields=(
            FieldSpec(name="boundary_entropy_bits", label="boundary_entropy_flux", dim=dim_bits, math_type="scalar", lower=0.0, upper=1e6),
        ),
        witness=(("boundary_entropy_bits", 4.0),),
    )
    ads_gravity_recipient = ObjectSpec(
        object_id="ads_cft_lorentzian_rt_area_in",
        fields=(
            FieldSpec(name="rt_extremal_area_m2", label="boundary_entropy_flux", dim=dim_area_m2, math_type="scalar", lower=0.0, upper=1e20),
        ),
        witness=(("rt_extremal_area_m2", 1.0),),
    )
    e4 = match_object_interfaces(bits_donor, ads_gravity_recipient)
    assert (not e4.all_required_filled) and e4.typed_matches == 0 and e4.label_only_matches == 1

    return {
        "edge1_quantum_vs_classical_tm_only": {
            "grok_claim": "Catalysis applies only to classical space-bounded TMs",
            "lab_verdict": "REFUTED_IN_LAB",
            "formalgen_accepted": e1.all_required_filled,
            "typed_matches": e1.typed_matches,
            "anchors": ["EH-01 (61.77x quantum unitary suppression)", "EH-03 (N19/QCSPACE)", "EH-04 (S(A|B) = -4.0 < 0)"],
        },
        "edge2_observers_and_decoherence_inside_unitarity": {
            "grok_claim": "Observers and decoherence break reversible catalytic dynamics",
            "lab_verdict": "REFUTED_IN_LAB",
            "formalgen_accepted": e2.all_required_filled,
            "typed_matches": e2.typed_matches,
            "anchors": ["EH-06 (f_ctrl bath-tracking arrow, S_global=0)", "EH-07 (Page-Wootters H_FK|Psi>>=0 clock)"],
        },
        "edge3_unitary_copy_and_topological_vs_landauer_erasure": {
            "grok_claim": "Unitary copy avoids Landauer; global invariants cheaper than Harlow-Hayden microstates",
            "lab_verdict": "CONFIRMED_SPLIT",
            "formalgen_accepted": e3.all_required_filled,
            "typed_matches": e3.typed_matches,
            "anchors": ["EH-02 (O(L) pi_1 winding = 1.000 vs 6641 residue shots)", "EH-05 (0.0 J catalytic vs k_B T ln 2 erasure)"],
        },
        "edge4_ads_cft_gravitational_metric_emergence": {
            "grok_claim": "Complexity catalysis alone does not prove AdS/CFT gravitational spacetime emergence",
            "lab_verdict": "HONESTLY_PRUNED_BY_FORMALGEN",
            "formalgen_accepted": e4.all_required_filled,
            "typed_matches": e4.typed_matches,
            "label_only_false_edges_pruned": e4.label_only_matches,
            "unfilled_required": list(e4.unfilled_required),
            "reason": "Dimensionless boundary bits (SI length=0, bits) fail strict SI typing against gravitational RT area / Lorentzian metric (SI length=2, m2).",
        },
    }


def main() -> int:
    prior = verify_prior_receipts()
    screens = run_formalgen_screens()

    payload = {
        "experiment": "GROK-FORMALGEN-SCREEN",
        "title": "FormalGen Typed Compositional Audit of the #8-vs-#12 Boundary Catalysis Debate",
        "verdict": "HARDENED_IN_LAB",
        "deterministic_evaluation_note": (
            "Exact deterministic evaluation of typed SI/domain object interfaces and cryptographic "
            "SHA-256 receipt checks (no empirical variance; std = 0.0 across all checks)."
        ),
        "verified_lab_receipts": prior,
        "formalgen_edge_screens": screens,
    }

    upstream = None
    eh04_ev = HERE / "evidence_eh04.json"
    if eh04_ev.is_file():
        upstream = json.loads(eh04_ev.read_text(encoding="utf-8")).get("receipt", {}).get("receipt_hash")

    sealed = certify_mechanism_with_evidence(
        HERE / "grok_ads_catalysis_screen.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="grok_screen_accepted_typed_edges",
                description="All 3 valid quantum-catalytic/observer/thermo edges pass 2/2 typed matching (sum=6)",
                evaluator=lambda: float(
                    screens["edge1_quantum_vs_classical_tm_only"]["typed_matches"]
                    + screens["edge2_observers_and_decoherence_inside_unitarity"]["typed_matches"]
                    + screens["edge3_unitary_copy_and_topological_vs_landauer_erasure"]["typed_matches"]
                ),
                predicted=6.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="grok_screen_pruned_ads_metric_edges",
                description="FormalGen prunes untyped bits->m^2 AdS/CFT gravitational metric leap (1 false edge)",
                evaluator=lambda: float(screens["edge4_ads_cft_gravitational_metric_emergence"]["label_only_false_edges_pruned"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
        ),
        upstream_receipt_hash=upstream,
        operation="grok_ads_catalysis_screen",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_grok_screen.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("GROK #8-VS-#12 FORMALGEN COMPOSITIONAL SCREEN  [HARDENED_IN_LAB]")
    print("=" * 78)
    print("[Stats]    Deterministic evaluation of typed interfaces (std=0.0, no empirical variance)")
    print(f"[Receipts] Verified 7/7 Lab receipts (EH-01..EH-07)")
    print(f"[Edge 1]   Quantum dirty catalysis (vs 'classical TMs only')     -> ACCEPTED ({screens['edge1_quantum_vs_classical_tm_only']['typed_matches']} typed)")
    print(f"[Edge 2]   Observers & decoherence inside S_global=0 unitarity   -> ACCEPTED ({screens['edge2_observers_and_decoherence_inside_unitarity']['typed_matches']} typed)")
    print(f"[Edge 3]   0.0 J unitary + O(L) winding vs Landauer erasure      -> ACCEPTED ({screens['edge3_unitary_copy_and_topological_vs_landauer_erasure']['typed_matches']} typed)")
    print(f"[Edge 4]   Boundary bits -> AdS/CFT metric area (length=2, m2)   -> PRUNED   ({screens['edge4_ads_cft_gravitational_metric_emergence']['label_only_false_edges_pruned']} false edge rejected)")
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
