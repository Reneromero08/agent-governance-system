"""Check the repaired Lab paths against independent calculations and their failure cases."""
from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parent
sys.path.insert(0, str(ROOT))

from corpus.lab_mechanisms import get_mechanism_by_id as get
from formalgen import (
    CompositionalGraph, FormalGenPipeline, NumericalTestSpec, assemble_domain_chain_proof,
    certify_point, find_lean_binary, match_object_interfaces, record_obligations, source_review,
)
from formalgen.loader import mechanism_from_json, mechanism_from_text, mechanism_to_json
from formalgen.typing_and_feasibility import _verify_rational_witness

LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")
STUDIES = LAB / "FORMULA" / "active" / "v2_3"
SPECTRUM = get("eigen_mds_spectrum")
ALIGN = get("eigen_procrustes_align")
SCREEN = get("formula_df_alpha_screen")
THRESHOLD = get("formula_kuramoto_threshold")
WAVE = get("formula_meaning_wave_speed")


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def study(name):
    return mechanism_from_json(STUDIES / name / (name + ".mechanism.json"))


def with_witness(mechanism, obj_id, **changes):
    obj = mechanism.object_map()[obj_id]
    values = obj.witness_dict()
    assert changes.keys() <= values.keys()
    values.update(changes)
    return replace(mechanism, objects=tuple(
        replace(o, witness=tuple(values.items())) if o == obj else o for o in mechanism.objects
    ))


def test_fraction_round_trip_and_altered_spectral_point():
    wire = mechanism_to_json(SPECTRUM)
    assert '"121/49"' in wire
    assert mechanism_from_text(wire, Path("m.json")) == SPECTRUM
    with pytest.raises(ValueError):
        mechanism_from_text(wire.replace("121/49", "121/0"), Path("m.json"))
    for key in ("lambda_2", "participation_ratio", "power_law_alpha", "cumulative_variance_spectrum"):
        assert not source_review(with_witness(SPECTRUM, "centered_spectrum", **{key: 0.75})).passed


def test_spectral_fit_cannot_fall_back_to_an_unrelated_power_law():
    noisy = with_witness(SPECTRUM, "gram_matrix", d2_a=6.0)
    proof = assemble_domain_chain_proof([noisy, ALIGN])
    assert proof.scope == "linear_screen"
    assert any("separate fit" in issue for issue in proof.unresolved_conditions)


def test_disagreement_between_two_executable_routes_is_rejected():
    direct, first, second = SPECTRUM.morphisms
    # Scaling all three modes preserves the rank, C(1) and slope, yet changes
    # the eigenvalues and breaks the declared equality of the two full states.
    scaled = replace(second, law_expr=second.law_expr.replace("/2;", "/1;"))
    altered = replace(SPECTRUM, morphisms=(direct, first, scaled))
    review = source_review(altered)
    assert not review.passed and "paths disagree" in review.issues[0]


@LIVE
def test_eigen_buddy_and_spectral_replay_both_paths():
    mds = load_module(LAB / "EIGEN_HOLO/eigen_buddy/_lib/alignment/mds.py")
    spectral = load_module(LAB / "_lib/spectral.py")
    inputs = SPECTRUM.object_map()[SPECTRUM.entry_object].witness_dict()
    row = np.array([0, inputs["d2_a"], inputs["d2_b"], inputs["d2_c"]])
    matrix = row[np.bitwise_xor.outer(np.arange(4), np.arange(4))]
    anchors, modes, _ = mds.classical_mds(matrix)
    np.testing.assert_allclose(modes, [6, 3, 2], rtol=1e-12)
    direct = assemble_domain_chain_proof([SPECTRUM, ALIGN])
    staged = assemble_domain_chain_proof(
        [SPECTRUM, ALIGN],
        internal_paths=[("mds_row_center", "mds_column_center_spectrum"),
                        ("procrustes_orthogonal_alignment",)],
    )
    assert direct.exact_transfers == staged.exact_transfers
    for proof in (direct, staged):
        assert proof.scope == "equation_witness"
        assert certify_point(proof.point_lean).status == "lean_kernel_verified"
    first, = direct.exact_transfers
    assert first["d:participation_ratio"] == "121/49"
    curve = spectral.cumulative_variance_curve(modes)
    assert curve == sorted(curve) and curve[-1] == 1
    observed = {
        "power_law_alpha": spectral.power_law_alpha(modes),
        "participation_ratio": spectral.participation_ratio(modes),
        "cumulative_variance_spectrum": curve[0],
    }
    tests = tuple(NumericalTestSpec(key, "Eigen Buddy and shared spectral readout",
                                    lambda k=key: observed[k], float(Fraction(first["d:" + key])), 1e-12)
                  for key in observed)
    registered = FormalGenPipeline().register_mechanism(SPECTRUM, numerical_tests=tests)
    assert registered.accepted and registered.lean_certification["numerical_status"] == "passed"
    transform, _ = orthogonal_procrustes(anchors, anchors @ np.diag([-1, -1, 1]))
    np.testing.assert_allclose([1, 2, 2] @ transform, [-1, -2, 2], atol=1e-12)
    assert np.linalg.det(transform) == pytest.approx(float(direct.exact_states[-1]["rotation_det_sign"]))
    assert direct.exact_states[-1]["alignment_retrieval_accuracy"] == "1"


def test_alignment_and_product_guard_inputs():
    law, = ALIGN.morphisms
    zero_target = tuple((k, 0.0 if k.startswith("y") else v) for k, v in law.parameters)
    assert not source_review(replace(ALIGN, morphisms=(replace(law, parameters=zero_target),))).passed
    assert not source_review(with_witness(SCREEN, "df_alpha_verdict", df_alpha_product=18.0)).passed
    with pytest.raises(ValueError, match="violates"):
        assemble_domain_chain_proof([SPECTRUM, with_witness(SCREEN, "df_alpha_verdict", sample_size_n=5)])


def test_spectral_rank_cannot_drive_feistel_depth():
    q07, q57 = study("q07_multiscale"), study("q57_mera_holography")
    target = q57.object_map()[q57.entry_object]
    for m, key in [(SPECTRUM, "centered_spectrum"), (ALIGN, "alignment_source_spectrum"),
                   (SCREEN, "df_alpha_observation")]:
        report = match_object_interfaces(m.object_map()[key], target)
        assert not report.all_required_filled and "feistel_rounds" in report.unfilled_required
    graph = CompositionalGraph([SPECTRUM, ALIGN, SCREEN, q07, q57])
    assert {(e.donor_mechanism, e.recipient_mechanism) for e in graph.compositional_edges
            if e.recipient_object == q57.entry_object} == {(q07.mechanism_id, q57.mechanism_id)}
    with pytest.raises(ValueError, match="typing"):
        assemble_domain_chain_proof([SPECTRUM, q57])


@LIVE
@pytest.mark.parametrize("first,second,quantity,expected", [
    (SPECTRUM, SCREEN, "df_alpha_product", "121/49"),
    (THRESHOLD, get("agents_lilq_context_rescue"), "critical_coupling_kc", "8/5"),
    (WAVE, get("agents_market_shift_regime"), "semiotic_wave_speed", "1/2"),
])
def test_empirical_paths_are_checked_only_at_interfaces(first, second, quantity, expected):
    pipeline = FormalGenPipeline()
    for model in (first, second):
        assert pipeline.register_mechanism(model).accepted
    report = pipeline.certify_chain([first.mechanism_id, second.mechanism_id])
    assert report["certified"] and report["scope"] == "interface_witness"
    assert report["opaque_laws"] and not report["equation_witness_verified"]
    assert not report["unresolved_conditions"]
    assert any(state.get(quantity) == expected for state in report["chain_proof"]["exact_states"])


def test_threshold_and_q32_follow_the_source_conventions():
    critical = THRESHOLD.object_map()["kuramoto_criticality"].witness_dict()
    gamma = THRESHOLD.object_map()["kuramoto_field"].witness_dict()["coherence_sigma"]
    g_zero = 1 / (math.pi * gamma)
    assert critical["critical_coupling_kc"] == pytest.approx(2 / (math.pi * g_zero))
    assert not source_review(with_witness(THRESHOLD, "kuramoto_criticality", pi_density_zero=0)).passed
    assert not source_review(with_witness(THRESHOLD, "kuramoto_criticality", critical_coupling_kc=1.28)).passed
    wave = WAVE.object_map()["meaning_wave_state"].witness_dict()
    inputs = WAVE.object_map()["meaning_field"].witness_dict()
    assert wave["semiotic_wave_speed"] == math.sqrt(inputs["coherence_sigma"] / inputs["entropy_gradient"])
    assert wave["wave_front_coherence"] == pytest.approx(math.exp(-inputs["coherence_sigma"]))
    assert not source_review(with_witness(WAVE, "meaning_wave_state", semiotic_wave_speed=2.0)).passed
    assert not source_review(with_witness(WAVE, "meaning_field", entropy_gradient=0)).passed


@LIVE
def test_q57_exact_claim_and_edited_claim():
    m = study("q57_mera_holography")
    src = assemble_domain_chain_proof([m]).point_lean
    claim = "check_q57_selected : q57Minimum (32 / 1 : Rat) (2 / 1 : Rat) (1 / 1 : Rat)"
    assert claim in src
    assert not certify_point(src.replace(claim, claim.replace("(1 / 1", "(2 / 1"))).passed
    damaged = replace(m, morphisms=(replace(m.morphisms[0], law_expr="a different topology"), m.morphisms[1]))
    assert record_obligations(damaged).opaque_laws
    assert assemble_domain_chain_proof([damaged]).scope != "equation_witness"


def test_q57_unit_graph_and_exhaustive_domain():
    mod = load_module(STUDIES / "q57_mera_holography/scripts/run_q57_mera_holography.py")
    solver = mod.MaxFlowAuditTracker()
    for n in (32, 64, 128):
        graph = mod.build_mera_primary_graph(n, 2)
        if n == 32:
            assert graph[0] == 56 and graph[1] == {k: k for k in range(32)}
            assert graph[2] == ([(i, 32 + i // 2, 1) for i in range(48)]
                                + [(48 + i, 48 + (i + 1) % 8, 1) for i in range(8)])
        for start in range(n):
            for length in range(1, n // 2 + 1):
                a = {(start + j) % n for j in range(length)}
                cut = solver.exact_min_cut(*graph, a, n)
                assert 1 <= cut <= 4 and 8 * cut <= n
                if n == 32 and start == 0 and length == 2:
                    assert cut == 1
    assert solver.calls == 10752 and solver.failures == 0


def test_legacy_audit_api_rechecks_exact_values_without_rounding():
    args = (["x"], [(0, 1, False, False)], [({"x": 1}, ">=", 1e-12)])
    assert _verify_rational_witness(*args, [1e-12])
    assert not _verify_rational_witness(*args, [0])
    assert not _verify_rational_witness(*args, [])
