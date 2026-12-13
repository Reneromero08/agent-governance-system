"""Compare cost witnesses against the sealed sweeps and reject stale transfers."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from formalgen import (
    CompositionalGraph, FormalGenPipeline, assemble_domain_chain_proof, audit_evidence_file,
    certify_point, find_lean_binary, record_obligations,
)
from formalgen.loader import mechanism_from_json

ENTROPY = ROOT.parent / "CAT_CAS/active/entropy_hardening"
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def record(n):
    path, = ENTROPY.glob(f"eh{n:02d}_*.mechanism.json")
    return mechanism_from_json(path)


def evidence(n):
    path = ENTROPY / f"evidence_eh{n:02d}.json"
    assert not audit_evidence_file(path)
    return json.loads(path.read_bytes())


def test_all_cost_endings_use_the_transferred_record_width():
    # Keep this regression independent of unrelated discoveries in the Lab.
    models = {n: record(n) for n in (1, 3, 4, 5, 6, 7, 10, 12, 15)}
    q25 = mechanism_from_json(ROOT.parent / "FORMULA/active/v2_3/q25_sigma/q25_sigma.mechanism.json")
    by_id = {m.mechanism_id: m for m in [*models.values(), q25]}
    graph = CompositionalGraph(list(by_id.values())).enumerate_certified_chains(
        max_length=len(by_id), include_paths=True,
    )
    assert not graph["truncated"] and not graph["rejected_chain_count"]
    for n in (5, 15):
        widths = []
        for row in graph["screened_paths"]:
            ids = row["mechanisms"]
            if ids[-1] != models[n].mechanism_id:
                continue
            proof = assemble_domain_chain_proof([by_id[mid] for mid in ids])
            assert proof.scope == "equation_witness" and not proof.opaque_steps
            width = 3 if ids[-2] == models[7].mechanism_id else 1
            widths.append(width)
            state, result = proof.exact_states[-2:]
            if n == 5:
                assert state == {"erased_bits": str(width), "bath_temp_K": "1"}
                heat = {1: "9.5699297e-24", 3: "2.8709789e-23"}[width]
                assert Fraction(result["Q_diss_J"]) == Fraction(heat)
            else:
                assert state["query_bits"] == str(width) and state["bulk_bits_V"] == "1000"
                assert Fraction(result["clean_space_ratio"]) == Fraction("10.02")
        assert sorted(widths) == [1] * 10 + [3] * 3


def test_eh15_matches_every_sealed_cost_row():
    model = record(15)
    costs = evidence(15)["option8_vs_option12_cost_dominance"]
    rows = costs["cost_table_rows"]
    assert len(rows) == 16
    inputs = model.object_map()[model.entry_object].witness_dict()
    assert model.object_map()[model.exit_object].witness_dict()["clean_space_ratio"] == (
        costs["peak_V1e12_T1_clean_space_advantage"]
    )
    for row in rows:
        state = {**inputs, "bulk_bits_V": row["bulk_size_V_bits"], "runs_K": row["counterfactual_runs_K"]}
        proof = assemble_domain_chain_proof([model], initial_state=state)
        result = proof.exact_states[-1]
        assert proof.scope == "equation_witness"
        assert result["I_ready_bits"] == "1"
        assert Fraction(result["clean_space_ratio"]) == Fraction(str(row["clean_space_ratio_12_over_8"]))


@pytest.mark.parametrize("volume", [1000, 1024, 12345, 2**39, 10**12])
def test_eh15_rounding_away_from_the_declared_input(volume):
    state = {"bulk_bits_V": volume, "runs_K": 2, "query_bits": 3, "runtime_fid": 1}
    proof = assemble_domain_chain_proof([record(15)], initial_state=state)
    with localcontext() as ctx:
        ctx.prec = 60
        v = Decimal(volume)
        expected = (v * Decimal(2).ln() / v.ln()).sqrt().quantize(Decimal("0.01"))
    assert Fraction(proof.exact_states[-1]["clean_space_ratio"]) == Fraction(expected)


def test_eh05_matches_temperature_sweep_and_zero_erasures():
    model = record(5)
    rows = evidence(5)["landauer_temperature_bridge"]["temperature_rows"]
    for temp in [1, *(row["T_kelvin"] for row in rows), 1000]:
        for bits in [0, 1, 1000]:
            state = {"bath_temp_K": temp, "erased_bits": bits}
            proof = assemble_domain_chain_proof([model], initial_state=state)
            result = proof.exact_states[-1]
            assert result["delta_F_J"] == result["Q_diss_J"]
            heat = Fraction(result["Q_diss_J"])
            with localcontext() as ctx:
                ctx.prec = 60
                ideal = Decimal("1.380649e-23") * Decimal(2).ln() * Decimal(temp) * bits
                assert Fraction(ideal) <= heat <= Fraction(ideal * Decimal("1.0000001"))
            if bits == 1:
                for row in rows:
                    if row["T_kelvin"] == temp:
                        assert float(heat) == pytest.approx(row["landauer_1bit_min_heat_J"], rel=1e-7, abs=0)


@LIVE
@pytest.mark.parametrize("n,key,expected", [
    (5, "Q_diss_J", Fraction("9.5699297e-24")),
    (15, "clean_space_ratio", Fraction("10.02")),
])
def test_live_cost_chains_propagate_real_inputs(n, key, expected):
    pipeline = FormalGenPipeline()
    models = [record(10), record(n)]
    for model in models:
        registration = pipeline.register_mechanism(model)
        assert registration.accepted and registration.lean_certification["scope"] == "equation_witness"
    report = pipeline.certify_chain([m.mechanism_id for m in models])
    assert report["equation_witness_verified"] and not report["receipt_errors"]
    assert not report["chain_proof"]["interface_steps"]
    assert Fraction(report["computed_output"][key]) == expected
    assert record_obligations(replace(model, title="Edited record")).opaque_laws


@LIVE
@pytest.mark.parametrize("n,old,wrong", [
    (15, "(501 / 50 : Rat)", "(158389 / 1 : Rat)"),
    (15, "(501 / 50 : Rat)", "(1001 / 100 : Rat)"),
    # Change only the energy ratio, leaving the equal volume argument intact.
    (15, "(1000 / 1 : Rat) := by", "(1001 / 1 : Rat) := by"),
    (5, "(95699297 /", "(95699296 /"),
])
def test_kernel_rejects_stale_value_wrong_rounding_or_wrong_energy(n, old, wrong):
    src = assemble_domain_chain_proof([record(10), record(n)]).point_lean
    claim = next(line for line in src.splitlines() if line.startswith(f"theorem check_eh{n:02d}Point"))
    assert old in claim
    assert not certify_point(src.replace(claim, claim.replace(old, wrong))).passed


def test_incompatible_physical_inputs_are_not_screened_as_valid_routes():
    models = [record(i) for i in (4, 6, 13, 11)]
    graph = CompositionalGraph(models).enumerate_certified_chains(max_length=4)
    assert not graph["truncated"] and graph["screened_chain_count"] == 0
    assert graph["rejected_chain_count"] == 7
    reasons = [r["reason"] for r in graph["rejected_samples"]]
    assert sum("EH-11" in reason for reason in reasons) == 5
    assert sum("EH-13" in reason for reason in reasons) == 4


@LIVE
def test_partial_interface_checks_never_report_a_computed_result():
    models = [record(4), record(13), record(11)]
    pipeline = FormalGenPipeline()
    for m in models:
        assert pipeline.register_mechanism(m).accepted
    report = pipeline.certify_chain([m.mechanism_id for m in models])
    assert not report["certified"] and not report["equation_witness_verified"]
    assert len(report["model_conflicts"]) == 2
    assert "EH-13" in report["reason"] and "EH-11" in report["reason"]
    assert report["point"]["status"] == "lean_kernel_verified"
    assert report["canonical_receipt"]["metadata"]["model_conflicts"] == report["model_conflicts"]
    assert report["computed_output"] is None
    proof = report["chain_proof"]
    assert proof["exact_states"][-3] == {"delta_S_A": "0", "delta_K_A": "0", "S_A_post_bits": "4"}
    assert proof["exact_states"][-2] == {"rt_mincut_bits": "4"}
    assert Fraction(proof["exact_states"][-1]["A_RT_m2"]) == 4 * Fraction("7.24277806733e-70")
    first, second = proof["interface_steps"]
    assert not first["independent_fields"] and not first["input_matches_example"]
    assert second["independent_fields"] == ["wedge_recovery_fid"]
    assert second["checked_fields"] == ["A_RT_m2"] and not second["input_matches_example"]
