"""End-to-end integration tests for FormalGen on the 12-mechanism THOUGHT/LAB corpus.

Covers:
  - CompositionalGraph Fig. 5 pruning benchmark (KG -> Typed -> Compositional)
  - Negative trap rejection (signal_time mismatch, SI m/s mismatch, joint LP trap)
  - Zero-search 2- and 3-mechanism proof-reuse chain enumeration & certification
  - Addition, Substitution, and Crossover genetic operators on Lab mechanisms
  - Full 4-stage FormalGenPipeline emitting verified `formula_evidence` canonical
    receipts chained cleanly with all 4 THOUGHT/LAB/_lib/receipt.py layers.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = FORMALGEN_ROOT.parent
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

from corpus.lab_mechanisms import BRIDGE_PAIRS, build_lab_mechanism_corpus, get_mechanism_by_id
from formalgen import (
    CompositionalGraph,
    FieldSpec,
    FormalGenPipeline,
    MorphismSpec,
    NumericalTestSpec,
    ObjectSpec,
    fault_check_mutation,
    mutate_addition,
    mutate_crossover,
    mutate_substitution,
)
from formalgen.schema import DIM_DIMENSIONLESS, DIM_PROB


def _load_lab_receipt():
    spec = importlib.util.spec_from_file_location(
        "formalgen_test_lab_receipt",
        str(LAB_ROOT / "_lib" / "receipt.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compositional_graph_prunes_traps_and_certifies_savant_chains():
    corpus = build_lab_mechanism_corpus()
    graph = CompositionalGraph(corpus)
    bench = graph.benchmark_pruning()

    assert bench["total_directed_object_pairs"] > 500
    assert bench["kg_edge_count"] > bench["typed_edge_count"] >= bench["compositional_edge_count"] > 0
    assert bench["compositional_pruning_fraction"] > 0.5
    assert "compositional_precision" not in bench
    assert bench["exact_rational_edge_count"] == bench["compositional_edge_count"] > 0

    # Every declared Savant cross-lab bridge pair must appear as a compositional edge
    comp_pairs = {
        (e.donor_mechanism, e.recipient_mechanism)
        for e in graph.compositional_edges
        if e.donor_object == get_mechanism_by_id(e.donor_mechanism).exit_object
        and e.recipient_object == get_mechanism_by_id(e.recipient_mechanism).entry_object
    }
    for src_id, dst_id in BRIDGE_PAIRS:
        assert (src_id, dst_id) in comp_pairs, f"Expected bridge {(src_id, dst_id)} missing"

    # Negative trap: df_alpha_joint_trap must NOT appear as a compositional edge
    trap_edges = [
        e for e in graph.compositional_edges if e.recipient_object == "df_alpha_joint_trap"
    ]
    assert trap_edges == [], f"Joint-linear trap leaked into compositional edges: {trap_edges}"

    # Zero-search proof-reuse chains across 2 and 3 mechanisms
    chains = graph.enumerate_certified_chains(max_length=3, max_chains=100)
    assert chains["total_certified_chains"] >= 7
    assert chains["chains_by_length"].get("2", 0) >= 6
    assert chains["chains_by_length"].get("3", 0) >= 1


def test_genetic_mutators_addition_substitution_and_crossover():
    # 1. Substitution: replace law inside fixed (src, dst) boundary
    align = get_mechanism_by_id("eigen_procrustes_align")
    target = align.morphisms[0]
    replacement = MorphismSpec(
        morphism_id="procrustes_orthogonal_svdsafe",
        src=target.src,
        dst=target.dst,
        law_expr="top1_retrieval(svd_orthogonal_procrustes(C_k, Df, reg=1e-8))",
        provenance="derived",
        domain_proof_id="proof_procrustes_svdsafe",
        assumptions=("shared_anchors >= 32", "orthogonal_procrustes_svd"),
    )
    mut_sub = mutate_substitution(
        parent=align,
        new_mechanism_id="eigen_procrustes_svdsafe",
        target_morphism_id=target.morphism_id,
        replacement_morphism=replacement,
    )
    assert mut_sub.mutation_operator == "substitution"
    assert fault_check_mutation(mut_sub) == []

    # 2. Addition: extend exit with calibrated confidence readout
    cal_obj = ObjectSpec(
        object_id="calibrated_alignment_score",
        fields=(
            FieldSpec(
                name="calibrated_acc",
                label="calibrated_alignment_accuracy",
                dim=DIM_PROB,
                math_type="probability",
                lower=0.0,
                upper=1.0,
            ),
        ),
        witness=(("calibrated_acc", 0.92),),
    )
    add_law = MorphismSpec(
        morphism_id="calibrate_alignment_margin",
        src=align.exit_object,
        dst="calibrated_alignment_score",
        law_expr="clip(retrieval_acc * 0.98, 0, 1)",
        provenance="derived",
        domain_proof_id="proof_calibrate_margin",
        assumptions=("retrieval_acc in [0,1]",),
    )
    mut_add = mutate_addition(
        parent=align,
        new_mechanism_id="eigen_procrustes_calibrated",
        added_morphism=add_law,
        extra_objects=(cal_obj,),
        new_exit_object="calibrated_alignment_score",
    )
    assert mut_add.mutation_operator == "addition"
    assert fault_check_mutation(mut_add) == []

    # 3. Crossover: transfer kuramoto_order_law into meaning-field wave-speed mechanism
    recipient = get_mechanism_by_id("formula_meaning_wave_speed")
    donor = get_mechanism_by_id("formula_kuramoto_threshold")
    donor_m = donor.morphisms[0]
    entry_map = MorphismSpec(
        morphism_id="cross_entry_semiotic_to_kuramoto",
        src=recipient.entry_object,
        dst=donor_m.src,
        law_expr="map_entropy_coherence(nabla_S, sigma)",
        provenance="derived",
        domain_proof_id="proof_cross_entry",
        assumptions=("shared_entropy_coherence_domain",),
    )
    exit_map = MorphismSpec(
        morphism_id="cross_exit_kuramoto_to_wave",
        src=donor_m.dst,
        dst=recipient.exit_object,
        law_expr="wave_speed_from_order_param(kc, r)",
        provenance="assumed",
        domain_proof_id="proof_cross_exit",
        assumptions=("phase_coherence_wave_coupling",),
    )
    mut_cross = mutate_crossover(
        recipient=recipient,
        donor=donor,
        new_mechanism_id="formula_kuramoto_meaning_crossover",
        donor_morphism_ids=(donor_m.morphism_id,),
        entry_map=entry_map,
        exit_map=exit_map,
    )
    assert mut_cross.mutation_operator == "crossover"
    assert mut_cross.parent_mechanisms == (recipient.mechanism_id, donor.mechanism_id)
    assert fault_check_mutation(mut_cross) == []


def test_pipeline_end_to_end_and_all_four_receipt_layers():
    lab_receipt = _load_lab_receipt()
    corpus = build_lab_mechanism_corpus()
    pipe = FormalGenPipeline()

    # Seed Layer 1 (tape) -> Layer 2 (holo_weights) -> Layer 3 (formula_evidence via FormalGen) -> Layer 4 (conversation_bundle)
    h0 = lab_receipt.sha256_bytes(b"formalgen-4layer-seed")
    r_tape = lab_receipt.build_receipt("tape", "xor_roundtrip", h0, h0)
    r_holo = lab_receipt.build_receipt(
        "holo_weights", "borrow_compute_return", h0, h0, parent_receipt_hash=r_tape["receipt_hash"]
    )

    # Register entire 12-mechanism corpus in pipeline
    for mech in corpus:
        rec = pipe.register_mechanism(mech, parent_receipt_hash=r_holo["receipt_hash"])
        assert rec.accepted, f"Mechanism {mech.mechanism_id} failed pipeline: {rec}"
        assert rec.canonical_receipt["layer"] == "formula_evidence"
        assert lab_receipt.verify_receipt(rec.canonical_receipt) == []

    # Register a mechanism with a numerical test in a fresh pipeline (2.46 predicted vs 2.45 simulated)
    num_pipe = FormalGenPipeline()
    spec_ok = NumericalTestSpec(
        test_id="rigidity_ratio_check",
        description="Predicted 2.46 vs simulated 2.45 flexural rigidity ratio",
        evaluator=lambda: 2.45,
        predicted=2.46,
        rel_tol=0.02,
    )
    rec_num = num_pipe.register_mechanism(
        get_mechanism_by_id("eigen_mds_spectrum"),
        numerical_tests=(spec_ok,),
        parent_receipt_hash=r_holo["receipt_hash"],
    )
    assert rec_num.accepted is True
    assert rec_num.numerical_results[0]["passed"] is True

    # Fail-closed numerical rejection (large discrepancy rejects acceptance)
    spec_bad = NumericalTestSpec(
        test_id="bad_wall_law_check",
        description="Free-fiber wall law disagrees by 53.8%",
        evaluator=lambda: 1.538,
        predicted=1.0,
        rel_tol=0.05,
    )
    rec_fail = num_pipe.register_mechanism(
        get_mechanism_by_id("formula_df_alpha_screen"),
        numerical_tests=(spec_bad,),
    )
    assert rec_fail.accepted is False

    # Certify a 3-mechanism Savant bridge chain and chain Layer 4 (conversation_bundle) on top
    chain_cert = pipe.certify_chain(
        ["cat_cas_xor_tape", "holo_borrow_return", "cat_chat_bundle_attest"],
        parent_receipt_hash=r_holo["receipt_hash"],
    )
    assert chain_cert["certified"] is True
    r_formula = chain_cert["canonical_receipt"]
    assert r_formula["layer"] == "formula_evidence"
    assert r_formula["parent_receipt_hash"] == r_holo["receipt_hash"]
    assert lab_receipt.verify_receipt(r_formula) == []

    h_post = lab_receipt.sha256_bytes(b"formalgen-bundle-post")
    r_chat = lab_receipt.build_receipt(
        "conversation_bundle",
        "formalgen_certified_bundle",
        h0,
        h_post,
        parent_receipt_hash=r_formula["receipt_hash"],
        pure_catalytic=False,
    )
    assert lab_receipt.verify_receipt(r_chat) == []
    assert {r_tape["layer"], r_holo["layer"], r_formula["layer"], r_chat["layer"]} == set(
        lab_receipt.VALID_LAYERS
    )


def test_real_lean_kernel_verification_and_broken_tactic_rejection():
    from formalgen import certify_lean_source, find_lean_binary, generate_mechanism_lean

    lean_bin = find_lean_binary()
    if lean_bin is None:
        pytest.skip("Lean 4 binary not installed in PATH or ELAN_HOME/toolchains")

    mech = get_mechanism_by_id("cat_cas_xor_tape")
    src, _ = generate_mechanism_lean(mech)

    # 1. Valid certificate must compile cleanly in the real Lean 4 kernel
    ok = certify_lean_source(src)
    assert ok.passed is True
    assert ok.lean_binary_available is True
    assert ok.status == "lean_kernel_verified", ok

    # 2. A broken tactic inside the editable proof block preserves lock but MUST fail the Lean kernel
    broken = src.replace("exact f.domain_ok x hx", "exact trivial", 1)
    assert broken != src
    bad = certify_lean_source(broken, original_locked_source=src)
    assert bad.passed is False
    assert bad.status == "failed"
    assert any("LEAN_KERNEL_ERROR" in e for e in bad.audit_errors)
