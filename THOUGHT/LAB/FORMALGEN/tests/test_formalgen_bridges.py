"""Compare exact finite bridge outputs with independent computations."""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from corpus.lab_mechanisms import get_mechanism_by_id as get
from formalgen import assemble_domain_chain_proof, certify_point, find_lean_binary
from formalgen.bridges import _decay, _rounded

LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def test_q49_uses_the_separate_multi_size_sweep():
    path = ROOT.parent / "FORMULA/baselines/v2_2/q49_why_8e/verification_complete.json"
    data = json.loads(path.read_bytes())
    proof = assemble_domain_chain_proof([get("eigen_mds_spectrum"), get("formula_df_alpha_screen")])
    out = proof.exact_states[-1]
    assert out["sample_size_n"] == "4" and out["df_alpha_product"] == "121/49"
    assert out["universal_constant_rejected"] == "1"
    for model, sweep in data["sweep"].items():
        sizes = list(map(int, sweep))
        assert len(sizes) == 11 and min(sizes) == 20 and max(sizes) == 160
        slope, _ = np.polyfit(sizes, [row["product"] for row in sweep.values()], 1)
        assert slope > 0 and slope == pytest.approx(data["n_dependency"][model+"_slope"], abs=1e-14)
        if model == "MiniLM":
            assert float(Fraction(out["n_dependence_slope"])) == pytest.approx(slope, abs=1e-14)


def test_retrieval_is_one_conditional_observation():
    m = get("agents_lilq_context_rescue")
    proof = assemble_domain_chain_proof([get("formula_kuramoto_threshold"), m])
    assert proof.exact_states[-1] == {"rescue_accuracy": "1", "fragment_count_n": "4", "fragments_recovered": "4"}
    assert m.morphisms[0].provenance == "assumed"
    assert any("single outcome" in assumption for assumption in proof.combined_assumptions)
    with pytest.raises(ValueError, match="declared input"):
        assemble_domain_chain_proof([m], initial_state={"critical_coupling_kc": 2, "kuramoto_order_r": 0.75})


@LIVE
def test_regime_uses_unrounded_probability_and_threshold_is_reachable():
    m = get("agents_market_shift_regime")
    for speed, gradient, expected in [(0, 0, 0), (0.5, 2, 0), (1.7, 2, 1), (2, 3, 1)]:
        p = assemble_domain_chain_proof([m], initial_state={"semiotic_wave_speed": speed, "entropy_gradient": gradient})
        result = p.exact_states[-1]
        prob = 1/(1 + math.exp(-(speed + gradient/2 - 0.5)))
        assert float(Fraction(result["paradigm_shift_score"])) == round(prob, 2)
        assert int(result["regime_label"]) == expected == int(prob > 0.9)
        assert certify_point(p.point_lean).status == "lean_kernel_verified"
    assert assemble_domain_chain_proof([m], initial_state={
        "semiotic_wave_speed": 4, "entropy_gradient": 8}).scope == "interface_witness"


def test_axis_overlap_and_phase_attenuation():
    selector, cavity = get("cat_chat_phase_selector"), get("holo_phase_cavity")
    p = assemble_domain_chain_proof([selector, cavity])
    state = p.exact_states[-2]
    vec = np.sqrt([.01, .01, .01, .95, .01, .01, 0, 0])
    assert np.argmax(abs(vec)) == int(state["retained_eigenmode_axis"])
    assert float(Fraction(state["retained_mode_power"])) == pytest.approx(vec[3]**2)
    prev = 1
    for angle in [0, 0.35, 1, 2]:
        sample = {**state, "phase_error_rad": angle, "retained_mode_power": 0.95, "retained_eigenmode_axis": 3}
        row = assemble_domain_chain_proof([cavity], initial_state=sample).exact_states[-1]
        value = float(Fraction(row["sieved_routing_fidelity"]))
        assert value == round(.95 * math.exp(-angle**2/2), 12)
        assert value < prev and value + float(Fraction(row["mode_leakage"])) <= 1
        prev = value


def test_exponential_checks_decline_out_of_range_and_ambiguous_inputs():
    with pytest.raises(ValueError, match="interval"):
        _decay(Fraction(4))
    with pytest.raises(ValueError, match="Ambiguous"):
        _rounded(Fraction(1, 3), Fraction(2, 3), 2)


@LIVE
@pytest.mark.parametrize("mid,old,wrong", [
    ("formula_df_alpha_screen", "30786869580986530277", "30786869580986530276"),
    ("cat_chat_phase_selector", "1,1,1,95,1", "1,1,95,1,1"),
    ("holo_phase_cavity", "223389665049", "223389665048"),
    ("agents_lilq_context_rescue", "705/1000", "704/1000"),
    ("formula_meaning_wave_speed", "3032653298563167", "3032653298563166"),
    ("agents_market_shift_regime", "(73 / 100 : Rat)", "(72 / 100 : Rat)"),
])
def test_bad_outputs_and_inputs_fail_in_lean(mid, old, wrong):
    src = assemble_domain_chain_proof([get(mid)]).point_lean
    assert old in src
    assert not certify_point(src.replace(old, wrong)).passed
