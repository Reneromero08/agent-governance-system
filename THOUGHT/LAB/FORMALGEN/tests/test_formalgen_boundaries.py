"""Cross-check the finite clock and boundary claims against the original simulations."""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from formalgen import (
    assemble_domain_chain_proof, audit_evidence_file, certify_point, find_lean_binary,
    record_obligations,
)
from formalgen.loader import mechanism_from_json

ENTROPY = ROOT.parent / "CAT_CAS/active/entropy_hardening"
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def mechanism_path(n):
    path, = ENTROPY.glob(f"eh{n:02d}_*.mechanism.json")
    return path


def record(n):
    return mechanism_from_json(mechanism_path(n))


def experiment(n):
    path, = ENTROPY.glob(f"eh{n:02d}_*.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evidence(n):
    path = ENTROPY / f"evidence_eh{n:02d}.json"
    assert not audit_evidence_file(path)
    return json.loads(path.read_bytes())


def test_eh06_exact_inverse_agrees_with_both_full_control_measurements():
    model = record(6)
    sweep = experiment(6).run_quantum_control_sweep(np.random.default_rng(606))
    row = sweep["control_sweep_rows"][0]
    assert row == evidence(6)["quantum_unitary_control_sweep"]["control_sweep_rows"][0]
    assert row["k_controlled_bath_qubits"] == 6 and row["n_unmonitored_bath_qubits"] == 0
    proof = assemble_domain_chain_proof([model])
    assert proof.scope == "equation_witness"
    result = proof.exact_states[-1]
    assert int(result["F_restore"]) == row["exact_schur_haar_system_fidelity"] == row["mean_pure_shot_fidelity"]
    assert int(result["S_sys_post_bits"]) == row["exact_schur_haar_S_system_post_bits"] == 0
    assert int(result["S_global_post_bits"]) == row["S_global_bits"] == 0
    for sample in sweep["control_sweep_rows"][1:]:
        state = {"S_global_bits": 0, "f_ctrl": sample["control_fraction_f_ctrl"]}
        proof = assemble_domain_chain_proof([model], initial_state=state)
        assert proof.scope == "interface_witness"
        assert "check_bath_echo" not in proof.point_lean


def test_eh07_projection_and_sequential_route_match_the_record():
    driver = experiment(7)
    rng = np.random.default_rng(707)
    loop = driver.run_arm_a_timeless_commuting_loop(rng)
    assert loop["steps"] == 8 and loop["external_clock_ticks"] == 0
    assert loop["max_record_trace_dist"] < 1e-12 and loop["final_record_entropy_bits"] < 1e-12
    measured = driver.run_arm_b_page_wootters_clock(rng)
    rows = measured["step_rows"]
    assert rows == evidence(7)["arm_b_page_wootters_clock"]["step_rows"]
    assert len(rows) == 8
    for t, row in enumerate(rows):
        assert row["clock_tick_t"] == t and row["prob_t"] == 1 / 8
        assert row["conditional_evolution_fidelity"] == 1
        assert row["prefix_record_entropy_bits"] == round(float(np.log2(t + 1)), 6)
    proof = assemble_domain_chain_proof([record(7)])
    assert proof.scope == "equation_witness"
    assert float(proof.exact_states[-1]["S_record_prefix_bits"]) == measured["H_clock_measured_record_bits"]
    assert proof.exact_states[-1]["evolution_fidelity"] == "1"
    registration = record_obligations(record(7))
    assert registration.evaluated_laws == [m.morphism_id for m in record(7).morphisms]
    assert not registration.opaque_laws and not registration.unresolved


@LIVE
def test_alternate_clock_and_direct_sum_are_checked_in_lean():
    q07 = mechanism_from_json(ROOT.parent / "FORMULA/active/v2_3/q07_multiscale/q07_multiscale.mechanism.json")
    for model, before, after in [
        (record(7), "let labels := List.range 8", "let labels := List.range 7"),
        (q07, "0 :: 1 :: List.replicate", "1 :: 0 :: List.replicate"),
    ]:
        proof = record_obligations(model)
        assert proof.evaluated_laws == [m.morphism_id for m in model.morphisms]
        src = proof.lean(model.sha256())
        assert before in src and certify_point(src).status == "lean_kernel_verified"
        assert not certify_point(src.replace(before, after)).passed


def test_eh07_nonzero_residual_is_not_an_exact_history():
    state = {"S_global_bits": 0, "constraint_residual": 1e-14}
    proof = assemble_domain_chain_proof([record(7)], initial_state=state)
    assert proof.scope == "interface_witness"
    assert "check_eh07Point" not in proof.point_lean
    assert not record_obligations(replace(record(7), title="other clock")).evaluated_laws


def test_eh08_checks_all_six_depths_and_rejects_fractional_depth():
    m = record(8)
    src = m.object_map()[m.entry_object].witness_dict()
    assert src["Df"] == 2
    for depth in range(1, 7):
        p = assemble_domain_chain_proof([m], initial_state={**src, "Df": depth})
        assert p.scope == "equation_witness"
        expected = Fraction(16, 9) * Fraction(17, 20)**depth
        assert Fraction(p.exact_states[-1]["R_dimless"]) == round(expected, 12)
    for depth in (0, 1.5, 7):
        with pytest.raises(ValueError):
            assemble_domain_chain_proof([m], initial_state={**src, "Df": depth})
    assert evidence(8)["verdict"] == "SHARPENED_BOUNDARY"


def test_eh14_recomputes_the_measured_fits_at_the_original_size():
    driver = experiment(14)
    dps = driver.mp.mp.dps
    res = driver.verify_calabrese_cardy_and_lorentz_boost()
    assert driver.mp.mp.dps == dps
    driver.check_cft_record(mechanism_path(14), res)
    assert res["fit_inputs"] == evidence(14)["critical_cft_continuum"]["fit_inputs"]
    m = record(14)
    proof = assemble_domain_chain_proof([m])
    assert proof.scope == "equation_witness"
    assert {k: float(Fraction(v)) for k, v in proof.exact_states[-1].items()} == {
        "central_charge_c": res["calabrese_cardy_central_charge_c"],
        "ads2_R2": res["calabrese_cardy_ads2_R2"],
        "bw_boost_R2": res["bisognano_wichmann_hopping_R2"],
    }
    assert res["calabrese_cardy_central_charge_c"] != res["calabrese_cardy_exact_c"]
    other = assemble_domain_chain_proof([m], initial_state={"n_sites": 128})
    assert other.scope == "interface_witness" and "check_eh14Point" not in other.point_lean
    with pytest.raises(ValueError, match="fit outputs"):
        driver.check_cft_record(mechanism_path(14), {**res, "bisognano_wichmann_hopping_R2": .999})
    res["fit_inputs"]["hopping_1"] = 0
    with pytest.raises(ValueError, match="fit inputs"):
        driver.check_cft_record(mechanism_path(14), res)


@LIVE
@pytest.mark.parametrize("n,old,wrong", [(8, "depth.num.toNat", "1"), (14, "1000931", "1000000")])
def test_lean_checks_cascade_and_fit_equations(n, old, wrong):
    m = record(n)
    src = record_obligations(m).lean(m.sha256())
    assert old in src and certify_point(src).status == "lean_kernel_verified"
    assert not certify_point(src.replace(old, wrong)).passed


@LIVE
@pytest.mark.parametrize("recipient", [5, 15])
def test_clock_costs_use_the_full_measured_record(recipient):
    proof = assemble_domain_chain_proof([record(7), record(recipient)])
    assert proof.scope == "equation_witness" and not proof.interface_steps
    assert any("full measured clock record" in a for a in proof.combined_assumptions)
    assert proof.exact_states[1] == {"S_record_prefix_bits": "3", "evolution_fidelity": "1"}
    state, result = proof.exact_states[-2:]
    if recipient == 5:
        assert state == {"erased_bits": "3", "bath_temp_K": "1"}
        assert Fraction(result["Q_diss_J"]) == Fraction("2.8709789e-23")
    else:
        assert state["query_bits"] == "3" and state["runtime_fid"] == "1"
        assert Fraction(result["clean_space_ratio"]) == Fraction("10.02")
        assert "(1000 / 3 : Rat)" in proof.point_lean
    assert certify_point(proof.point_lean).passed


def test_eh11_basis_and_all_erased_pairs():
    driver = experiment(11)
    result = driver.verify_five_qubit_perfect_tensor_rt()
    assert result["perfect_tensor_cuts_verified"] == 41
    assert result["rt_boundary_regions_verified"] == 30
    assert result["two_qubit_erasures_verified"] == 10
    assert result["min_entanglement_wedge_recovery_fidelity"] == 1
    sealed = evidence(11)
    assert sealed["formalgen_certification"]["upstream_receipt_hash"] == evidence(13)["receipt"]["receipt_hash"]
    assert sealed["formalgen_planck_si_bridge"] == driver.check_formalgen_planck_area_bridge()

    # Independently construct four times |0_L> with the unnormalized projector.
    zero = np.eye(32)[0]
    for word in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"):
        zero = zero + driver.pauli_string(word) @ zero
    proof = assemble_domain_chain_proof([record(11)])
    table = proof.point_lean.split("def zeroCode : List Int :=", 1)[1].split("def codeSign", 1)[0]
    np.testing.assert_array_equal(json.loads(table), zero)
    code = np.stack([zero, driver.pauli_string("XXXXX") @ zero]).reshape([2] * 6)
    for pair in itertools.combinations(range(1, 6), 2):
        survivors = [i for i in range(1, 6) if i not in pair]
        cols = code.transpose([*survivors, 0, *pair]).reshape(8, 8)
        np.testing.assert_array_equal(cols.conj().T @ cols, 4 * np.eye(8))


@pytest.mark.parametrize("bits", [0, 1, 1.5, 2, 3, 4, 5])
def test_eh11_only_nontrivial_cuts_have_recovery(bits):
    proof = assemble_domain_chain_proof([record(11)], initial_state={"rt_mincut_bits": bits})
    with localcontext() as ctx:
        ctx.prec = 60
        scale = (4 * Decimal("2.61228e-70") * Decimal(2).ln()).quantize(Decimal("1e-81"))
    assert Fraction(proof.exact_states[-1]["A_RT_m2"]) == Fraction(bits) * Fraction(scale)
    if bits in (1, 2):
        assert proof.scope == "equation_witness"
        assert proof.exact_states[-1]["wedge_recovery_fid"] == "1"
    else:
        assert proof.scope == "interface_witness"
        assert len(proof.model_conflicts) == 1 and "EH-11" in proof.model_conflicts[0]
        step, = proof.interface_steps
        assert step["independent_fields"] == ["wedge_recovery_fid"]
        assert step["checked_fields"] == ["A_RT_m2"]


def test_eh12_fit_matches_the_experiment_and_preserves_the_lattice():
    driver = experiment(12)
    h = driver.build_local_hamiltonian(10)
    cone = driver.verify_lieb_robinson_light_cone(h, 10)
    arrow = driver.verify_bidirectional_janus_arrow(h, 10)
    driver.check_lattice_record(mechanism_path(12), cone, arrow)
    sealed = evidence(12)
    assert cone["arrival_rows"] == sealed["lieb_robinson_light_cone"]["arrival_rows"]
    assert len(arrow["janus_rows"]) == 15
    assert all(row["S_half_plus_t_bits"] == row["S_half_minus_t_bits"] for row in arrow["janus_rows"])
    assert evidence(14)["formalgen_certification"]["upstream_receipt_hash"] == sealed["receipt"]["receipt_hash"]
    proof = assemble_domain_chain_proof([record(12)])
    assert proof.scope == "equation_witness"
    result = proof.exact_states[-1]
    assert result["n_sites_post"] == proof.exact_states[0]["n_sites"] == "10"
    assert Fraction(result["v_LR"]) == Fraction(75, 32) == cone["emergent_speed_v_LR"]
    assert result["janus_asym_bits"] == result["S_global_post_bits"] == "0"
    cone["arrival_rows"][0]["arrival_time_t"] = 0.1
    with pytest.raises(ValueError, match="measured lattice"):
        driver.check_lattice_record(mechanism_path(12), cone, arrow)


def test_eh12_rejects_implicit_resize_and_never_extrapolates_the_ten_site_fit():
    models = [record(12), record(14)]
    for n in (8, 10, 127):
        state = {"n_sites": n, "S_origin_bits": 0}
        with pytest.raises(ValueError, match="n_sites_post"):
            assemble_domain_chain_proof(models, initial_state=state)
    proof = assemble_domain_chain_proof(models, initial_state={"n_sites": 256, "S_origin_bits": 0})
    assert proof.scope == "interface_witness"
    assert proof.exact_states[1]["n_sites_post"] == proof.exact_states[2]["n_sites"] == "256"
    assert proof.interface_steps[0]["checked_fields"] == ["n_sites_post"]
    assert "v_LR" in proof.interface_steps[0]["independent_fields"]


@LIVE
@pytest.mark.parametrize("start", [6, 12])
@pytest.mark.parametrize("cost", [5, 15])
def test_dynamics_via_clock_preserve_the_three_bit_input(start, cost):
    proof = assemble_domain_chain_proof([record(start), record(7), record(cost)])
    assert proof.scope == "equation_witness"
    key = "erased_bits" if cost == 5 else "query_bits"
    assert proof.exact_states[-2][key] == "3"
    assert certify_point(proof.point_lean).passed


def test_eh13_seeded_direction_and_measured_bounds():
    driver = experiment(13)
    result = driver.verify_entanglement_first_law(np.random.default_rng(1313))
    sealed = evidence(13)["entanglement_first_law"]
    assert result["total_perturbation_checks"] == 120
    assert result["relative_entropy_negative_violations"] == 0
    assert 0 < result["max_sampled_S_rel_over_eps_squared"] <= 1
    assert result["first_direction"] == sealed["first_direction"]
    assert result["reference_S_A0_nats_12dp"] == sealed["reference_S_A0_nats_12dp"]
    driver.check_recorded_samples(mechanism_path(13), result)
    result["first_direction"][0]["delta_K_nats"] += 1e-9
    with pytest.raises(ValueError, match="disagree"):
        driver.check_recorded_samples(mechanism_path(13), result)


def measured_proofs():
    model = record(13)
    data = evidence(13)["entanglement_first_law"]
    ref = Decimal(str(data["reference_S_A0_nats_12dp"]))
    bit = Decimal(2).ln()
    precision = Decimal("1e-9")
    initial = Fraction((ref / bit).quantize(precision))
    assert len(data["first_direction"]) == 6
    for row in data["first_direction"]:
        state = {"eps_amp": row["eps"], "S_A0_bits": initial}
        proof = assemble_domain_chain_proof([model], initial_state=state)
        assert proof.scope == "equation_witness"
        dst = {k: Fraction(v) for k, v in proof.exact_states[-1].items()}
        post = Decimal(str(row["S_post_nats"]))
        assert dst["S_A_post_bits"] == Fraction((post / bit).quantize(precision))
        assert dst["delta_S_A"] == Fraction(post - ref)
        assert dst["delta_K_A"] == Fraction(str(row["delta_K_nats"]))
        residual = dst["delta_K_A"] - dst["delta_S_A"]
        assert 0 <= residual <= Fraction(str(row["eps"])) ** 2
        assert abs(residual - Fraction(str(row["S_rel_nats"]))) <= Fraction("2e-12")
        yield proof


def test_eh13_all_measured_amplitudes():
    assert len(list(measured_proofs())) == 6


@pytest.mark.parametrize("initial,eps", [(0, 0), (4, 0), (1, 0.001), (1.602406193, 0.002)])
def test_eh13_never_extrapolates_a_sample(initial, eps):
    state = {"S_A0_bits": initial, "eps_amp": eps}
    proof = assemble_domain_chain_proof([record(13)], initial_state=state)
    assert proof.scope == "interface_witness"
    assert bool(proof.model_conflicts) == (not 0 < initial <= 3)
    step, = proof.interface_steps
    assert bool(step["independent_fields"]) == bool(eps)
    assert "check_eh13Point" not in proof.point_lean


@pytest.mark.parametrize("n", [6, 11, 12, 13])
def test_edited_record_does_not_inherit_boundary_proof(n):
    model = record(n)
    assert not record_obligations(model).opaque_laws
    assert record_obligations(replace(model, title="different record")).opaque_laws


@LIVE
def test_real_boundary_chain_uses_zero_perturbation_and_actual_cut():
    study = ROOT.parent / "FORMULA/active/v2_3/q57_mera_holography"
    q57 = mechanism_from_json(study / "q57_mera_holography.mechanism.json")
    proof = assemble_domain_chain_proof([q57, record(13), record(11)])
    assert proof.scope == "equation_witness" and not proof.interface_steps
    assert proof.exact_states[-4] == {"S_A0_bits": "1", "eps_amp": "0"}
    assert proof.exact_states[-3] == {"delta_S_A": "0", "delta_K_A": "0", "S_A_post_bits": "1"}
    assert Fraction(proof.exact_states[-1]["A_RT_m2"]) == Fraction("7.24277806733e-70")
    assert proof.point_lean.count("def lnBounds") == 1
    assert certify_point(proof.point_lean).passed


@LIVE
def test_repeated_law_keeps_both_input_specific_theorems():
    model = record(13)
    proof = assemble_domain_chain_proof([model, model])
    assert proof.scope == "equation_witness"
    src = proof.point_lean
    first, second = [line for line in src.splitlines() if line.startswith("theorem check_eh13Point")]
    assert "(1 / 1000 : Rat)" in first and "(0 / 1 : Rat)" in second
    assert certify_point(src).passed
    for claim in (first, second):
        wrong = claim.replace("(400641647 / 250000000 : Rat)", "(2 / 1 : Rat)", 1)
        assert wrong != claim
        assert not certify_point(src.replace(claim, wrong)).passed


@LIVE
def test_kernel_verifies_each_measured_ledger():
    for proof in measured_proofs():
        assert certify_point(proof.point_lean).passed


@LIVE
@pytest.mark.parametrize("n,old,wrong", [
    (6, "if bath - tracked = 0", "if bath - tracked = 1"),
    (6, "i = 0 ∧ b = 0", "i = 1 ∧ b = 0"),
    (7, "if t = u then 1/4 else 0", "if t = u then 1/4 else 1/4"),
    (7, "(3 / 1 : Rat) (8 / 1 : Rat)", "(1 / 1 : Rat) (8 / 1 : Rat)"),
    (11, "[1,0,0,-1", "[1,0,0,1"),
    (11, "4 * (gain : Int)", "3 * (gain : Int)"),
    (11, "724277806733 /", "724276000000 /"),
    (12, "[3,9,16,25", "[3,8,16,25"),
    (12, "(75 / 32 : Rat)", "(11719 / 5000 : Rat)"),
    (12, "(10 / 1 : Rat) (0 / 1 : Rat) (2588847 /", "(256 / 1 : Rat) (0 / 1 : Rat) (2588847 /"),
    (13, "(1 / 1000 : Rat)", "(1 / 200 : Rat)"),
    (13, "(400641647 / 250000000 : Rat)", "(1110814512401 / 1000000000000 : Rat)"),
    (13, "(541 / 1562500000 : Rat)", "(0 / 1 : Rat)"),
])
def test_kernel_rejects_corrupted_code_scale_or_ledger(n, old, wrong):
    src = assemble_domain_chain_proof([record(n)]).point_lean
    assert old in src
    assert not certify_point(src.replace(old, wrong)).passed
