"""Regressions for the December FormalGen review, including the three live FORMULA records."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cli
from formalgen import (
    CompositionalGraph, DimensionVec, FieldSpec, FormalGenPipeline, LinearConstraint,
    MechanismRecord, MorphismSpec, NonlinearConstraint, ObjectSpec, assemble_domain_chain_proof,
    audit_evidence_file, audit_theory_directory, certify_point, check_joint_feasibility,
    fault_check_mutation, find_lean_binary, match_object_interfaces, record_obligations,
    diagonal_morphism, identity_morphism, sha256_record, source_review, tensor_objects,
)
from formalgen.loader import mechanism_from_json, mechanism_from_text, mechanism_to_json

FORMULA = ROOT.parent / "FORMULA" / "active" / "v2_3"
IDS = ("q25_sigma", "q07_multiscale", "q57_mera_holography")
LIVE_LEAN = pytest.mark.skipif(not find_lean_binary(), reason="needs a live Lean kernel")


def field(name="x", label="review_value", kind="scalar", lo=0.0, hi=1.0):
    return FieldSpec(name, label, DimensionVec(), kind, lo, hi)


def obj(name, label="review_value", lo=0.0):
    return ObjectSpec(name, (field(label=label, lo=lo),), witness=(("x", lo),))


def model(name="a", expr="out.x = in.x", src=None, dst=None):
    src = src or obj("src")
    dst = dst or obj("dst")
    step = MorphismSpec("step", src.object_id, dst.object_id, expr, "assumed", "review_law")
    return MechanismRecord(name, "Arithmetic review", "TEST", "synthetic:review", (src, dst),
                           (step,), src.object_id, dst.object_id,
                           predeclared_test_criteria=("output in target domain",))


@pytest.fixture(scope="module")
def formula():
    return [mechanism_from_json(FORMULA / mid / f"{mid}.mechanism.json") for mid in IDS]


def test_out_of_range_constant_and_corrupt_witness_rejected():
    bad = model(expr="out.x = 2")
    rec = FormalGenPipeline().register_mechanism(bad)
    assert not rec.accepted and not rec.lean_certification["passed"]
    assert "violates" in rec.source_review.issues[0]
    assert not source_review(model(dst=replace(obj("dst"), witness=(("x", 2.0),)))).passed
    assert not source_review(model(expr="out.x = 1 / in.x")).passed
    guarded = replace(model().morphisms[0], nonzero_guards=("x != 0",))
    assert not source_review(replace(model(), morphisms=(guarded,))).passed


def test_kernel_source_depends_on_actual_law_and_rejects_opaque_code():
    zero = record_obligations(model(expr="out.x = 0"))
    one = record_obligations(model(expr="out.x = 1"))
    assert zero.lean("same") != one.lean("same")
    opaque = record_obligations(model(expr="out.x = outside_function(x)"))
    assert opaque.opaque_laws == ["step"] and not opaque.evaluated_laws
    assert "outside_function" not in opaque.lean("same")


@LIVE_LEAN
def test_check_requires_equations_for_standalone_and_alternate_routes(tmp_path, formula, capsys):
    cases = [model("exact"), model("prose", "unmeasured"), replace(formula[1], title="Changed hypothesis")]
    paths = []
    for m in cases:
        path = tmp_path / f"{m.mechanism_id}.mechanism.json"
        path.write_text(mechanism_to_json(m))
        paths.append(str(path))
    assert cli.main(["check", "--json", "--require-equations", *paths]) == 1
    result = json.loads(capsys.readouterr().out)
    assert all(r["accepted"] for r in result["checked_files"])
    assert result["record_equations"] == {
        "required": True, "checked": 3, "verified": 1, "gaps": ["prose", "q07_multiscale"],
    }
    assert result["checked_files"][-1]["scope"] == "partial_equation_witness"
    code, result = cli.run_check(paths[:1], False, False, require_equations=True)
    assert code == 0 and result["record_equations"]["verified"] == 1


def test_reference_controls_use_the_complete_screen_and_verified_rows_only():
    corpus = cli.build_lab_mechanism_corpus()
    graph = CompositionalGraph(corpus)
    paths = graph.enumerate_certified_chains(include_paths=True)
    paths["sample_chains"] = []
    control = cli._reference_controls(graph, paths, None)
    assert control["matched"] == control["expected"] == 7
    assert control["correct_rejections"] == control["expected_rejections"] == 3
    assert control["false_positives"] == 0 and control["equation_verified"] is None
    verification = {"chains": [
        {"mechanisms": pair, "certified": i != 0, "equation_witness_verified": i != 1}
        for i, pair in enumerate(cli.BRIDGE_PAIRS)
    ]}
    assert cli._reference_controls(graph, paths, verification)["equation_verified"] == 5
    assert "reference_controls" not in cli._graph_payload([model()])["benchmark"]


def test_reference_controls_expose_a_false_positive_even_with_linear_witnesses():
    corpus = list(cli.build_lab_mechanism_corpus())
    mid, donor, trap, _ = cli.NEGATIVE_CONTROLS[0]
    i = next(i for i, m in enumerate(corpus) if m.mechanism_id == mid)
    m = corpus[i]
    compatible = m.object_map()[donor].field_map()["phase_error_rad"]
    objects = tuple(replace(o, fields=(compatible,), witness=((compatible.name, .35),))
                    if o.object_id == trap else o for o in m.objects)
    corpus[i] = replace(m, objects=objects)
    bench = cli._graph_payload(corpus)["benchmark"]
    assert bench["kg_retention_fraction"] == bench["kg_precision"]
    assert bench["typed_retention_fraction"] == bench["typed_precision"]
    assert "compositional_precision" not in bench and "linear_witness_fraction" not in bench
    assert bench["exact_rational_edge_count"] == bench["compositional_edge_count"]
    controls = bench["reference_controls"]
    assert controls["correct_rejections"] == 2 and controls["false_positives"] == 1
    assert controls["negative_controls"][0]["observed"] == "accepted"


def test_opaque_maps_still_enforce_independent_guards():
    m = model(expr="empirical description")
    guarded = replace(m.morphisms[0], nonzero_guards=("x",))
    m = replace(m, morphisms=(guarded,))
    assert not source_review(m).passed
    with pytest.raises(ValueError, match="violates"):
        assemble_domain_chain_proof([m])
    assert assemble_domain_chain_proof([m], initial_state={"x": 1}).scope == "interface_witness"


def test_tensor_qualifies_each_constraint_without_renaming_functions_or_exponents():
    local = replace(obj("out"), nonlinear_constraints=(
        NonlinearConstraint("x == sqrt(in.x ** 2) + 1e-12"),
    ))
    product = tensor_objects(local, local)
    assert [c.expr for c in product.nonlinear_constraints] == [
        f"{side}_x == sqrt(in.{side}_x ** 2) + 1e-12" for side in ("L", "R")
    ]


@LIVE_LEAN
def test_identity_and_diagonal_preserve_both_nonlinear_spectra():
    src = cli.get_mechanism_by_id("eigen_mds_spectrum").object_map()["centered_spectrum"]
    dst, diag = diagonal_morphism(src)
    ident = identity_morphism(src)
    m = replace(model(src=src, dst=dst), morphisms=(ident, diag))
    registration = record_obligations(m)
    assert registration.evaluated_laws == [ident.morphism_id, diag.morphism_id]
    proof = assemble_domain_chain_proof([m], internal_paths=[(ident.morphism_id, diag.morphism_id)])
    assert proof.scope == "equation_witness"
    assert proof.exact_states[-1] == {
        f"{side}_{k}": v for side in ("L", "R") for k, v in proof.exact_states[0].items()
    }
    assert certify_point(proof.point_lean).status == "lean_kernel_verified"
    damaged = replace(dst, witness=tuple(
        (k, 1.0 if k == "R_participation_ratio" else v) for k, v in dst.witness))
    with pytest.raises(ValueError, match="R_participation_ratio"):
        record_obligations(replace(m, objects=(src, damaged)))
    altered = replace(m, morphisms=(replace(diag, provenance="assumed"),))
    assert record_obligations(altered).opaque_laws == [diag.morphism_id]


def test_transfer_must_be_reachable_and_digest_commits_to_the_points():
    zero = model(expr="out.x = 0")
    with pytest.raises(ValueError, match="violates"):
        assemble_domain_chain_proof([zero, model("b", src=obj("src", lo=0.5))])
    first = assemble_domain_chain_proof([model(), model("b")])
    second = assemble_domain_chain_proof([model(), model("b")], initial_state={"x": "1/3"})
    assert first.certificate_sha256 == second.certificate_sha256
    assert first.bound_certificate_sha256 != second.bound_certificate_sha256
    assert second.exact_transfers == ({"d:x": "1/3"},)
    assert first.scope == second.scope == "equation_witness"
    with pytest.raises(ValueError, match="violates"):
        assemble_domain_chain_proof([model()], initial_state={})


def test_optional_field_is_solved_at_actual_output():
    recipient = ObjectSpec(
        "src", (field(), replace(field("y", label="optional"), required=False)),
        linear_constraints=(LinearConstraint((("x", 1.0), ("y", -1.0)), "==", 0.0),),
        witness=(("x", 0.0), ("y", 0.0)),
    )
    proof = assemble_domain_chain_proof([model(expr="out.x = 1"), model("b", src=recipient)])
    assert proof.exact_transfers == ({"d:x": "1", "r:y": "1"},)


@LIVE_LEAN
def test_lean_rejects_a_changed_equation():
    proof = record_obligations(model(expr="out.x = 0"))
    lean = proof.lean("same")
    assert certify_point(lean).passed
    false = lean.replace("(0 / 1 : Rat) = (0 / 1 : Rat)", "(0 / 1 : Rat) = (2 / 1 : Rat)")
    assert false != lean and not certify_point(false).passed


@LIVE_LEAN
def test_formula_mask_sweep_checks_consistent_points_through_q57_cut(formula):
    digests = set()
    for h in range(9):
        proof = assemble_domain_chain_proof(formula, initial_state={"hash_entropy_bits": h, "feistel_rounds": 1})
        first, second = proof.exact_transfers
        sigma = Fraction(1, 2**h)
        assert first["d:coherence_sigma"] == second["d:coherence_sigma"] == str(sigma)
        assert first["r:fragment_df_a"] == first["r:fragment_df_b"] == "1"
        assert second["d:composed_df"] == "2"
        assert second["d:composed_survival_factor"] == str(sigma**2)
        assert proof.scope == "equation_witness"
        assert not proof.opaque_laws and not proof.unresolved_conditions
        assert proof.exact_states[-1] == {"rt_mincut_bits": "1", "global_bulk_bits": "32"}
        assert "check_q57_selected" in proof.point_lean and "check_q57_wire" in proof.point_lean
        result = certify_point(proof.point_lean)
        assert result.status == "lean_kernel_verified", result
        digests.add(proof.bound_certificate_sha256)
    assert len(digests) == 9


@LIVE_LEAN
def test_chain_cli_enforces_requested_scope(formula, tmp_path):
    files = [str(FORMULA / mid / f"{mid}.mechanism.json") for mid in IDS]
    code, pair = cli.run_chain(files[:2], require_equations=True)
    assert code == 0 and pair["equation_witness_verified"]
    assert pair["registrations"][0]["numerical_status"] == "not_run"
    code, triple = cli.run_chain(files, require_equations=True)
    assert code == 0 and triple["passed"] and triple["equation_witness_verified"]
    assert triple["point"]["status"] == "lean_kernel_verified"
    assert triple["scope"] == "equation_witness"
    code, custody = cli.run_chain(["cat_cas_xor_tape", "holo_borrow_return"], require_equations=True)
    assert code == 0 and custody["equation_witness_verified"]
    paths = []
    for mech in (model("unknown", expr="external measurement"), model("recipient")):
        path = tmp_path / f"{mech.mechanism_id}.mechanism.json"
        path.write_text(mechanism_to_json(mech))
        paths.append(str(path))
    code, opaque = cli.run_chain(paths, require_equations=True)
    assert code == 1 and not opaque["passed"] and not opaque["equation_witness_verified"]
    assert opaque["scope"] == "interface_witness"
    assert triple["canonical_receipt"]["metadata"]["bound_certificate_sha256"] == triple["bound_certificate_sha256"]


@pytest.mark.parametrize("error,tag", [
    (subprocess.TimeoutExpired("lean", 3), "LEAN_TIMEOUT"),
    (FileNotFoundError("lean"), "LEAN_EXEC_ERROR"),
])
def test_lean_process_errors_are_reported_without_crashing_or_passing(monkeypatch, error, tag):
    def fail(*args, **kwargs):
        assert kwargs["timeout"] == 3
        raise error

    monkeypatch.setattr("formalgen.lean_certifier.find_lean_binary", lambda: "lean")
    monkeypatch.setattr("formalgen.lean_certifier.subprocess.run", fail)
    result = certify_point(assemble_domain_chain_proof([model()]).point_lean, timeout_seconds=3)
    assert result.status == "failed" and not result.passed
    assert result.audit_errors[0].startswith(tag)


def test_static_audit_cannot_certify_chain(monkeypatch):
    monkeypatch.setattr("formalgen.lean_certifier.find_lean_binary", lambda: None)
    pipeline = FormalGenPipeline()
    for name in ("a", "b"):
        pipeline.register_mechanism(model(name))
    result = pipeline.certify_chain(["a", "b"])
    assert not result["certified"] and "live Lean" in result["reason"]


@LIVE_LEAN
def test_unresolved_nonlinear_condition_blocks_certification():
    src = replace(obj("src"), nonlinear_constraints=(NonlinearConstraint("unknown(x) = 1"),))
    pipeline = FormalGenPipeline()
    for m in (model(), model("b", src=src)):
        pipeline.register_mechanism(m, require_equations=False)
    result = pipeline.certify_chain(["a", "b"], require_equations=False)
    assert result["unresolved_conditions"] and not result["certified"]
    assert not source_review(model(src=replace(src, nonlinear_constraints=(NonlinearConstraint("x^2 = -1"),)))).passed


def test_retained_equation_and_domain_must_match_accepted_parent():
    parent = model()
    retained = replace(parent.morphisms[0], retained_from="a")
    child = replace(parent, mechanism_id="child", mutation_operator="addition",
                    parent_mechanisms=("a",), morphisms=(retained,))
    assert not fault_check_mutation(child, {"a": parent})
    assert fault_check_mutation(child, {})
    forged = replace(child, morphisms=(replace(retained, law_expr="out.x = 1"),))
    assert fault_check_mutation(forged, {"a": parent})
    untagged = replace(forged, morphisms=(replace(forged.morphisms[0], retained_from=None),))
    assert fault_check_mutation(untagged, {"a": parent})
    assert not fault_check_mutation(replace(untagged, morphisms=(
        replace(untagged.morphisms[0], domain_proof_id="fresh_proof"),
    )), {"a": parent})
    assert fault_check_mutation(replace(child, objects=(obj("src", lo=0.5), obj("dst"))), {"a": parent})
    pipeline = FormalGenPipeline()
    assert pipeline.register_mechanism(parent).accepted
    assert not pipeline.register_mechanism(forged).accepted


def solve(left, right, rhs, coefficient=1.0, sense="=="):
    a = ObjectSpec("a", (left,))
    b = ObjectSpec("b", (right,), linear_constraints=(LinearConstraint((("x", coefficient),), sense, rhs),))
    return check_joint_feasibility(a, b, (("x", "x"),))


@pytest.mark.parametrize("sense", ["==", ">="])
def test_problem_constants_are_never_rounded_away(sense):
    assert not solve(field(hi=0), field(), 1e-12, sense=sense).feasible


def test_small_positive_open_interval_and_decimal_intake():
    result = solve(replace(field(), strict_lower=True), field(), 1e-7)
    assert result.exact_witness == {"d:x": "1/10000000"}
    text = mechanism_to_json(model()).replace('"upper": 1.0', '"upper": 1.00000000000000001')
    with pytest.raises(ValueError, match="precision"):
        mechanism_from_text(text, Path("review.mechanism.json"))


@pytest.mark.parametrize("kind", ["integer", "boolean"])
def test_fractional_discrete_value_rejected(kind):
    assert not solve(field(kind=kind), field(kind=kind), 1.0, 2.0).feasible


def test_alternative_bindings_are_order_independent():
    choices = (field("p", hi=0.0), field("q", lo=1.0))
    for fields in (choices, choices[::-1]):
        match = match_object_interfaces(ObjectSpec("a", fields), obj("b", lo=1.0))
        assert match.matched_bindings == (("q", "x"),)


def test_incomplete_interfaces_skip_solver(monkeypatch):
    def unexpected(*args):
        pytest.fail("No pair has a matching wire")

    monkeypatch.setattr("formalgen.compositional_graph.check_joint_feasibility", unexpected)
    graph = CompositionalGraph([model(), model("b", src=obj("s", "other"), dst=obj("t", "other"))])
    assert graph.benchmark_pruning()["feasibility_checks"] == 0
    assert all(e.feasibility_reason == "not_evaluated_incomplete_typing" for e in graph.connections)


def test_membership_independent_of_display_and_traversal_caps(tmp_path):
    mechanisms = []
    for i in range(21):
        mechanisms.extend([model(f"a{i}", src=obj("s", f"in{i}"), dst=obj("t", f"shared{i}")),
                           model(f"b{i}", src=obj("s", f"shared{i}"), dst=obj("t", f"out{i}"))])
    result = audit_theory_directory(tmp_path, mechanisms)
    assert result["screened_chain_count"] == 21 and result["chained_mechanism_count"] == 42
    assert result["isolated_mechanisms"] == []
    capped = CompositionalGraph(mechanisms).enumerate_certified_chains(max_chains=1)
    assert capped["truncated"] and len(capped["chained_mechanisms"]) == 42


def test_graph_checks_beyond_sample_and_fails_without_lean(monkeypatch):
    monkeypatch.setattr("formalgen.lean_certifier.find_lean_binary", lambda: None)
    # Four interchangeable records give 12 pairs and 24 triples.
    mechanisms = [model(name) for name in "abcd"]
    monkeypatch.setattr(cli, "_collect_mechanisms", lambda: (mechanisms, [], []))
    code, graph = cli.run_graph()
    assert code == 0 and "verification" not in graph
    assert len(graph["sample_chains"]) == 20 and graph["screened_chain_count"] == 36
    code, graph = cli.run_graph(verify=True)
    report = graph["verification"]
    assert code == 1 and not report["passed"]
    assert report["checked"] == report["failed"] == 36 and not report["certified"]
    assert len({r["chain_id"] for r in report["chains"]}) == 36
    assert all("live Lean" in r["reason"] for r in report["chains"])
    assert all(r["computed_output"] is None for r in report["chains"])
    assert report["verified_witnesses_sha256"] == sha256_record({})


@LIVE_LEAN
def test_graph_verifies_long_paths_and_distinguishes_opaque_steps(monkeypatch, capsys):
    # Two different mechanisms both call their opaque law "step".
    mechanisms = [model(name, "empirical" if name in "ad" else "x = x",
                        src=obj("in", f"wire{i}"), dst=obj("out", f"wire{i+1}"))
                  for i, name in enumerate("abcd")]
    monkeypatch.setattr(cli, "_collect_mechanisms", lambda: (mechanisms, [], []))
    assert cli.main(["graph", "--verify", "--all-lengths", "--json"]) == 0
    graph = json.loads(capsys.readouterr().out)
    report = graph["verification"]
    assert graph["chains_by_length"] == {"2": 3, "3": 2, "4": 1}
    assert report["checked"] == report["certified"] == 6 and not report["failed"]
    assert report["equation_witness"] == 1 and report["interface_witness"] == 5
    assert [r["mechanisms"] for r in report["chains"] if r["equation_witness_verified"]] == [["b", "c"]]
    for row in report["chains"]:
        if row["opaque_steps"]:
            assert row["computed_output"] is None
            assert row["interface_steps"][0]["independent_fields"] == ["x"]
        else:
            assert row["computed_output"] == {"x": "0"}
    assert report["opaque_steps"] == [
        {"mechanism_id": name, "morphism_id": "step", "affected_chains": 3, "only_gap_chains": 2}
        for name in "ad"
    ]
    assert report["record_set_sha256"] == sha256_record({m.mechanism_id: m.sha256() for m in mechanisms})
    assert report["verified_witnesses_sha256"] == sha256_record({
        r["chain_id"]: r["bound_certificate_sha256"] for r in report["chains"]
    })
    assert all(len(r["receipt_hash"]) == 64 and not r["receipt_errors"] for r in report["chains"])
    assert cli.main(["graph", "--require-equations"]) == 1
    assert "verified equation witness" in capsys.readouterr().out


@LIVE_LEAN
def test_graph_verification_fails_on_truncation_or_changed_witness(monkeypatch):
    mechanisms = [model(), model("b")]
    monkeypatch.setattr(cli, "_collect_mechanisms", lambda: (mechanisms, [], []))
    monkeypatch.setattr(cli, "GRAPH_MAX_CHAINS", 1)
    code, graph = cli.run_graph(verify=True)
    assert graph["truncated"] and graph["verification"]["certified"] == 1
    assert code == 1 and "truncated" in graph["verification"]["failures"][0]

    chains = CompositionalGraph(mechanisms).enumerate_certified_chains(include_paths=True)
    chains["screened_paths"][0]["bound_certificate_sha256"] = "0" * 64
    report = cli._verify_graph(mechanisms, chains, require_equations=False)
    assert not report["passed"] and report["failed"] == report["equation_witness"] == 1
    assert "witness changed" in report["chains"][0]["reason"]
    assert report["chains"][0]["computed_output"] is None
    assert report["chains"][1]["computed_output"] == {"x": "0"}


@pytest.mark.parametrize("damage", ["payload", "lock", "upstream", "numeric", "record"])
def test_nested_evidence_tampering_rejected(tmp_path, formula, damage):
    source = FORMULA / IDS[1]
    mech_name = f"{IDS[1]}.mechanism.json"
    mechanism = tmp_path / mech_name
    mechanism.write_text((source / mech_name).read_text())
    evidence = tmp_path / "results" / "evidence_q07.json"
    evidence.parent.mkdir()
    data = json.loads((source / "results" / evidence.name).read_text())
    evidence.write_text(json.dumps(data))
    assert audit_evidence_file(evidence) == []
    cert = data["formalgen_certification"]
    if damage == "payload":
        data["measured_value"] = 42
    elif damage == "lock":
        cert["lean_lock_sha256"] = "0" * 64
    elif damage == "upstream":
        cert["upstream_receipt_hash"] = "1" * 64
    elif damage == "numeric":
        cert["numerical_results"][0]["actual"] = 42
    elif damage == "record":
        mechanism.write_text(mechanism_to_json(replace(formula[1], title="different record")))
    damaged = tmp_path / "results" / "evidence_changed.json"
    damaged.write_text(json.dumps(data))
    assert audit_evidence_file(damaged)
    result = audit_theory_directory(tmp_path, [formula[1]])
    assert not result["strict_passed"] and result["evidence_custody"]["invalid_receipts"]


def test_changed_check_uses_indexed_nested_files(monkeypatch):
    root = cli.repo_root()
    m = FORMULA / IDS[0] / f"{IDS[0]}.mechanism.json"
    e = m.parent / "results" / "evidence_q25.json"
    staged = {m: m.read_text(), e: e.read_text()}
    rel = e.relative_to(root).as_posix()
    monkeypatch.setattr(cli, "staged_paths", lambda _: [rel])
    def read(path):
        if path not in staged:
            raise FileNotFoundError(path)
        return staged[path]

    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (staged, read))
    assert cli.run_check([], changed=True, skip_corpus=True)[0] == 0
    staged[e] = json.dumps(dict(json.loads(staged[e]), measured_value=42))
    code, payload = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1 and payload["staged_evidence_paths"] == [rel]
    assert "payload digest" in payload["failures"][0]


# --------------------------------------------------------------------------- #
# December 14 review regressions: Lean bypasses, pinning, fail-closed, LP,
# crossover retention, nested receipts, and --changed coverage.
# --------------------------------------------------------------------------- #
@LIVE_LEAN
def test_stop_tactic_and_raw_string_bypasses_are_rejected():
    from formalgen.lean_certifier import (
        audit_lean_certificate,
        certify_lean_source,
        generate_mechanism_lean,
    )

    header = "set_option autoImplicit false\n"
    stop_res = certify_lean_source(header + "theorem bogus : (1:Nat) = 2 := by\n  stop\n  rfl\n")
    assert not stop_res.passed and stop_res.status == "failed"
    assert any("LEAN_KERNEL_OUTPUT" in e or "LEAN_AXIOM_ERROR" in e for e in stop_res.audit_errors)

    def_stop = certify_lean_source(header + "def bad : Nat := by\n  stop\n")
    assert not def_stop.passed and def_stop.status == "failed"

    raw_sorry = header + 'def s : String := r#"a"b"#\ntheorem bogus : (1:Nat) = 2 := by sorry -- "\n'
    assert any("sorry" in e for e in audit_lean_certificate(raw_sorry))
    raw_res = certify_lean_source(raw_sorry)
    assert not raw_res.passed and raw_res.status == "failed"

    raw_axiom = header + 'def s : String := r##"a"#b"##\naxiom cheat : False\n'
    assert any("axiom" in e for e in audit_lean_certificate(raw_axiom))

    # Repairing a proof slot with `stop` preserves the lock hash but must still fail closed.
    orig, _ = generate_mechanism_lean(cli.get_mechanism_by_id("cat_cas_xor_tape"))
    repaired_stop = orig.replace("  exact f.domain_ok x hx", "  stop", 1)
    rep_res = certify_lean_source(repaired_stop, original_locked_source=orig)
    assert not rep_res.passed and rep_res.status == "failed"


def test_fake_lean_binary_rejected_and_toolchain_sort_is_numeric(monkeypatch, tmp_path):
    from formalgen.lean_certifier import _toolchain_sort_key, certify_lean_source, generate_mechanism_lean

    monkeypatch.delenv("THOUGHT_LEAN_BIN", raising=False)
    monkeypatch.setenv("LEAN_BIN", "/bin/true")
    assert find_lean_binary() is None

    code, _ = generate_mechanism_lean(cli.get_mechanism_by_id("cat_cas_xor_tape"))
    res = certify_lean_source(code)
    assert not res.passed and res.status == "audited_no_lean_binary"
    assert any("LEAN_UNAVAILABLE" in e for e in res.audit_errors)

    wrong_ver = tmp_path / "fake_lean"
    wrong_ver.write_text("#!/bin/sh\necho 'Lean (version 4.9.0, x86_64-unknown-linux-gnu, Release)'\n")
    wrong_ver.chmod(0o755)
    monkeypatch.setenv("LEAN_BIN", str(wrong_ver))
    assert find_lean_binary() is None

    assert _toolchain_sort_key(Path("leanprover--lean4---v4.35.0")) > _toolchain_sort_key(
        Path("leanprover--lean4---v4.9.0")
    )


def test_check_and_registration_fail_closed_without_lean(monkeypatch, tmp_path):
    monkeypatch.setattr("formalgen.lean_certifier.find_lean_binary", lambda: None)
    monkeypatch.setattr(cli, "find_lean_binary", lambda: None)
    m = model("no_lean_rec")
    rec = FormalGenPipeline().register_mechanism(m)
    assert not rec.accepted
    assert rec.lean_certification["status"] == "audited_no_lean_binary"

    path = tmp_path / "no_lean_rec.mechanism.json"
    path.write_text(mechanism_to_json(m))
    code, payload = cli.run_check([str(path)], changed=False, skip_corpus=True)
    assert code == 1 and not payload["passed"]
    assert payload["checked_files"][0]["accepted"] is False
    assert payload["checked_files"][0]["lean_status"] == "audited_no_lean_binary"


def test_feasibility_handles_narrow_and_large_open_intervals_and_small_rationals():
    narrow = check_joint_feasibility(
        ObjectSpec("a", (FieldSpec("x", "x", DimensionVec(), "scalar", 0.0, None, strict_lower=True),)),
        ObjectSpec("b", (FieldSpec("x", "x", DimensionVec(), "scalar", None, 1e-8, strict_upper=True),)),
        (("x", "x"),),
    )
    assert narrow.feasible and narrow.exact_rational_verified
    x_narrow = Fraction(narrow.exact_witness["d:x"])
    assert 0 < x_narrow < Fraction("1e-8")

    large = check_joint_feasibility(
        ObjectSpec("a", (FieldSpec("x", "x", DimensionVec(), "scalar", 1e11, None, strict_lower=True),)),
        ObjectSpec("b", (FieldSpec("x", "x", DimensionVec(), "scalar", None, 2e11),)),
        (("x", "x"),),
    )
    assert large.feasible and large.exact_rational_verified
    x_large = Fraction(large.exact_witness["d:x"])
    assert Fraction("1e11") < x_large <= Fraction("2e11")

    small_eq = solve(field(lo=0.0, hi=1.0), field(lo=0.0, hi=1.0), 1e-10, coefficient=3.0, sense="==")
    assert small_eq.feasible and small_eq.exact_rational_verified
    assert small_eq.exact_witness == {"d:x": "1/30000000000"}

    huge_den = solve(field(lo=0.0, hi=1.0), field(lo=0.0, hi=1.0), 1.0, coefficient=float(3**25), sense="==")
    assert huge_den.feasible and huge_den.exact_rational_verified
    assert Fraction(huge_den.exact_witness["d:x"]) == Fraction(1, 3**25)


def test_optional_recipient_field_does_not_kill_edge_or_report_unfilled():
    donor = ObjectSpec("d", (field("x", "req", lo=0.0, hi=1.0), field("y", "opt", lo=0.0, hi=0.0)))
    recip = ObjectSpec("r", (
        field("x", "req", lo=0.0, hi=1.0),
        FieldSpec("y", "opt", DimensionVec(), "scalar", 5.0, 5.0, required=False),
    ))
    match = match_object_interfaces(donor, recip)
    assert match.all_required_filled and match.unfilled_required == ()
    assert match.matched_bindings == (("x", "x"),)
    assert check_joint_feasibility(donor, recip, match.matched_bindings).feasible

    two_donors = ObjectSpec("d2", (field("a", "opt", lo=0.0, hi=0.0), field("b", "opt", lo=0.0, hi=0.0)))
    opt_only = ObjectSpec("r2", (FieldSpec("y", "opt", DimensionVec(), "scalar", 5.0, 5.0, required=False),))
    match2 = match_object_interfaces(two_donors, opt_only)
    assert match2.unfilled_required == ()
    assert not match2.all_required_filled


def test_crossover_preserves_previously_retained_morphism_across_renaming():
    from formalgen import mutate_addition, mutate_crossover

    g = model("G")
    d = mutate_addition(
        g, "D",
        added_morphism=MorphismSpec("extra", "dst", "out2", "out.x = in.x", "derived", "p_extra"),
        extra_objects=(obj("out2", "extra_val"),),
    )
    r = model("R")
    x = mutate_crossover(
        r, d, "X", ("step",),
        entry_map=MorphismSpec("xe", "dst", "src", "out.x = in.x", "derived", "p_xe"),
        exit_map=MorphismSpec("xx", "dst", "dst", "out.x = in.x", "derived", "p_xx"),
    )
    parents = {"G": g, "D": d, "R": r}
    assert fault_check_mutation(x, parents) == []
    # Mutating the renamed retained law must still trigger P4.
    tampered = replace(
        x,
        morphisms=tuple(
            replace(m, law_expr="out.x = 1") if m.morphism_id == "D__step" else m
            for m in x.morphisms
        ),
    )
    assert any("P4:" in issue for issue in fault_check_mutation(tampered, parents))


@LIVE_LEAN
def test_nested_receipt_and_int_key_payload_seal_and_verify(tmp_path):
    from formalgen import NumericalTestSpec, certify_mechanism_with_evidence
    from formalgen.diagnostics import audit_evidence_paths
    from formalgen.pipeline import _load_receipt_module

    mech = model("nested_rec", expr="out.x = in.x")
    mpath = tmp_path / "nested_rec.mechanism.json"
    mpath.write_text(mechanism_to_json(mech))

    rec_mod = _load_receipt_module()
    h = rec_mod.sha256_bytes(b"tape-state")
    tape_receipt = rec_mod.build_receipt("tape", "xor_roundtrip", h, h)
    payload = {"tape_receipt": tape_receipt, "buckets": {2: 1, 10: 1}}
    sealed = certify_mechanism_with_evidence(
        mpath, payload, numerical_tests=(NumericalTestSpec("t1", "ok", lambda: 1, 1, rel_tol=0),),
    )
    ev_path = tmp_path / "evidence_nested.json"
    ev_path.write_text(json.dumps(sealed))
    assert audit_evidence_file(ev_path) == []

    # Corrupting the embedded receipt must still fail closed.
    bad_nested = json.loads(ev_path.read_text())
    bad_nested["tape_receipt"]["receipt_hash"] = "0" * 64
    bad_nested_path = tmp_path / "evidence_bad_nested.json"
    bad_nested_path.write_text(json.dumps(bad_nested))
    assert any("FG-REC-001" in e for e in audit_evidence_file(bad_nested_path))

    # Corrupting the sealed payload must roll back valid_receipts accounting completely.
    bad_payload = json.loads(ev_path.read_text())
    bad_payload["buckets"]["2"] = 99
    bad_payload_path = tmp_path / "evidence_bad_payload.json"
    bad_payload_path.write_text(json.dumps(bad_payload))
    summary = audit_evidence_paths([bad_payload_path])
    assert summary["valid_receipts"] == 0 and summary["invalid_receipts"]


def test_is_science_path_covers_receipt_libs_and_compass_pins():
    assert cli.is_science_path("THOUGHT/LAB/_lib/receipt.py")
    assert cli.is_science_path("THOUGHT/LAB/EIGEN_HOLO/holo/weights/lib/holo_receipt.py")
    assert cli.is_science_path("THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/studies/inquiry/active_inquiry/Inquiry.lean")
    assert not cli.is_science_path("THOUGHT/LAB/CAT_CAS/README.md")


def test_enumeration_does_not_mark_truncated_when_extra_candidate_is_rejected():
    # a -> b is feasible (out.x = 0 into x in [0,1]); a -> c is rejected at assembly (out.x = 0 into x in [0.5, 1]).
    a = model("a", expr="out.x = 0")
    b = model("b", src=obj("src", lo=0.0), dst=obj("dst", "other_b"))
    c = model("c", src=obj("src", lo=0.5), dst=obj("dst", "other_c"))
    res = CompositionalGraph([a, b, c]).enumerate_certified_chains(max_length=2, max_chains=1)
    assert res["screened_chain_count"] == 1
    assert res["rejected_chain_count"] == 1
    assert res["truncated"] is False
