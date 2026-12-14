"""Adversarial and boundary regression tests for FormalGen."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from formalgen import (
    DimensionVec,
    FieldSpec,
    FormalGenPipeline,
    LinearConstraint,
    MechanismRecord,
    MorphismSpec,
    NumericalTestSpec,
    ObjectSpec,
    audit_evidence_file,
    certify_mechanism_with_evidence,
    check_joint_feasibility,
    fault_check_mutation,
    find_lean_binary,
    match_object_interfaces,
    mutate_addition,
    mutate_crossover,
)
from formalgen.diagnostics import audit_evidence_paths
from formalgen.lean_certifier import audit_lean_certificate, certify_lean_source
from formalgen.loader import mechanism_from_json, mechanism_to_json
from formalgen.pipeline import _load_receipt_module

COMPASS_SELF_EXPANDING = (
    ROOT.parent / "CAT_CAS" / "active" / "birth_of_a_compass" / "self_expanding_compass"
)
LIVE_LEAN = pytest.mark.skipif(not find_lean_binary(), reason="needs a live Lean kernel")

SELF_EXPANDING_PATHS = {
    "condition_source": COMPASS_SELF_EXPANDING / "learning_the_hidden_sources" / "condition_source.mechanism.json",
    "choose_continuation": COMPASS_SELF_EXPANDING / "learning_the_hidden_sources" / "choose_continuation.mechanism.json",
    "index_batches": COMPASS_SELF_EXPANDING / "reusing_a_full_index" / "index_batches.mechanism.json",
    "certify_batches": COMPASS_SELF_EXPANDING / "reusing_a_full_index" / "certify_batches.mechanism.json",
    "shadow_score": COMPASS_SELF_EXPANDING / "revising_the_learning_schedule" / "shadow_score.mechanism.json",
    "expire_evidence": COMPASS_SELF_EXPANDING / "revising_the_learning_schedule" / "expire_evidence.mechanism.json",
}

SELF_EXPANDING_PAIRS = (
    ("condition_source", "choose_continuation"),
    ("index_batches", "certify_batches"),
    ("shadow_score", "expire_evidence"),
)


def _field(
    name: str = "x",
    label: str = "adv_value",
    kind: str = "scalar",
    lo: float | None = 0.0,
    hi: float | None = 1.0,
    *,
    strict_lower: bool = False,
    strict_upper: bool = False,
    required: bool = True,
) -> FieldSpec:
    return FieldSpec(
        name,
        label,
        DimensionVec(),
        kind,
        lo,
        hi,
        strict_lower=strict_lower,
        strict_upper=strict_upper,
        required=required,
    )


def _obj(
    object_id: str,
    label: str = "adv_value",
    lo: float | None = 0.0,
    hi: float | None = 1.0,
    *,
    witness_val: float | None = None,
) -> ObjectSpec:
    w_val = lo if witness_val is None else witness_val
    witness = (("x", w_val),) if w_val is not None else None
    return ObjectSpec(object_id, (_field(label=label, lo=lo, hi=hi),), witness=witness)


def _model(
    mechanism_id: str = "a",
    expr: str = "out.x = in.x",
    src: ObjectSpec | None = None,
    dst: ObjectSpec | None = None,
    proof_id: str = "adv_law",
) -> MechanismRecord:
    src_obj = src or _obj("src")
    dst_obj = dst or _obj("dst")
    step = MorphismSpec("step", src_obj.object_id, dst_obj.object_id, expr, "assumed", proof_id)
    return MechanismRecord(
        mechanism_id=mechanism_id,
        title="Adversarial regression mechanism",
        door="TEST",
        source_ref="synthetic:adversarial",
        objects=(src_obj, dst_obj),
        morphisms=(step,),
        entry_object=src_obj.object_id,
        exit_object=dst_obj.object_id,
        predeclared_test_criteria=("output in target domain",),
    )


# --------------------------------------------------------------------------- #
# 1. Six newly pinned self_expanding_compass records
# --------------------------------------------------------------------------- #
@LIVE_LEAN
def test_self_expanding_compass_records_and_directed_pairs_certify():
    pipeline = FormalGenPipeline()
    for mid, path in SELF_EXPANDING_PATHS.items():
        mech = mechanism_from_json(path)
        assert mech.mechanism_id == mid
        rec = pipeline.register_mechanism(mech)
        assert rec.accepted, f"{mid} failed registration: {rec.source_review.issues} / {rec.lean_certification}"
        assert rec.lean_certification["scope"] == "equation_witness"
        assert rec.lean_certification["point_status"] == "lean_kernel_verified"
        assert rec.lean_certification["status"] == "lean_kernel_verified"

    for donor_id, recipient_id in SELF_EXPANDING_PAIRS:
        chain = pipeline.certify_chain([donor_id, recipient_id])
        assert chain["certified"] is True, f"{donor_id} -> {recipient_id}: {chain.get('reason')}"
        assert chain["scope"] == "equation_witness"
        assert chain["equation_witness_verified"] is True
        assert chain["point"]["status"] == "lean_kernel_verified"
        assert chain["lean"]["status"] == "lean_kernel_verified"
        assert chain["receipt_errors"] == []


# --------------------------------------------------------------------------- #
# 2. Feasibility adversarial matrix
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        (0.0, 1e-8),
        (0.0, 1e-10),
        (1e-9, 2e-9),
    ],
)
def test_feasibility_narrow_open_intervals(lo: float, hi: float):
    donor = ObjectSpec("a", (_field("x", "x", lo=lo, hi=None, strict_lower=True),))
    recip = ObjectSpec("b", (_field("x", "x", lo=None, hi=hi, strict_upper=True),))
    res = check_joint_feasibility(donor, recip, (("x", "x"),))
    assert res.feasible is True
    assert res.exact_rational_verified is True
    assert res.exact_witness is not None
    x_val = Fraction(res.exact_witness["d:x"])
    assert Fraction(str(lo)) < x_val < Fraction(str(hi))


@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        (1e9, 2e9),
        (1e11, 2e11),
        (1e12, None),
    ],
)
def test_feasibility_large_open_intervals(lo: float, hi: float | None):
    donor = ObjectSpec("a", (_field("x", "x", lo=lo, hi=None, strict_lower=True),))
    recip = ObjectSpec("b", (_field("x", "x", lo=0.0, hi=hi, strict_upper=False),))
    res = check_joint_feasibility(donor, recip, (("x", "x"),))
    assert res.feasible is True
    assert res.exact_rational_verified is True
    assert res.exact_witness is not None
    x_val = Fraction(res.exact_witness["d:x"])
    assert x_val > Fraction(str(lo))
    if hi is not None:
        assert x_val <= Fraction(str(hi))


@pytest.mark.parametrize(
    ("coeff", "rhs", "expected"),
    [
        (3.0, 1e-10, Fraction(1, 3 * 10**10)),
        (7.0, 1e-10, Fraction(1, 7 * 10**10)),
        (float(3**25), 1.0, Fraction(1, 3**25)),
    ],
)
def test_feasibility_small_and_huge_denominator_equalities(coeff: float, rhs: float, expected: Fraction):
    donor = ObjectSpec("a", (_field("x", "x", lo=0.0, hi=1.0),))
    recip = ObjectSpec(
        "b",
        (_field("x", "x", lo=0.0, hi=1.0),),
        linear_constraints=(LinearConstraint((("x", coeff),), "==", rhs),),
    )
    res = check_joint_feasibility(donor, recip, (("x", "x"),))
    assert res.feasible is True
    assert res.exact_rational_verified is True
    assert res.exact_witness is not None
    assert Fraction(res.exact_witness["d:x"]) == expected


def test_feasibility_coupled_two_variable_exact_equality_system():
    donor = ObjectSpec("a", (_field("x", "x", lo=0.0, hi=1.0), _field("y", "y", lo=0.0, hi=1.0)))
    recip = ObjectSpec(
        "b",
        (_field("x", "x", lo=0.0, hi=1.0), _field("y", "y", lo=0.0, hi=1.0)),
        linear_constraints=(
            LinearConstraint((("x", 3.0), ("y", 7.0)), "==", 1e-10),
            LinearConstraint((("x", 1.0), ("y", -1.0)), "==", 0.0),
        ),
    )
    res = check_joint_feasibility(donor, recip, (("x", "x"), ("y", "y")))
    assert res.feasible is True
    assert res.exact_rational_verified is True
    assert res.exact_witness is not None
    x_val = Fraction(res.exact_witness["d:x"])
    y_val = Fraction(res.exact_witness["d:y"])
    assert 3 * x_val + 7 * y_val == Fraction("1e-10")
    assert x_val - y_val == 0
    assert x_val == Fraction(1, 10**11)


def test_feasibility_negative_controls_must_fail():
    # x == 0 and x >= 1e-12
    c1 = check_joint_feasibility(
        ObjectSpec("a", (_field("x", "x", lo=0.0, hi=1.0),), linear_constraints=(LinearConstraint((("x", 1.0),), "==", 0.0),)),
        ObjectSpec("b", (_field("x", "x", lo=0.0, hi=1.0),), linear_constraints=(LinearConstraint((("x", 1.0),), ">=", 1e-12),)),
        (("x", "x"),),
    )
    assert c1.feasible is False

    # x > 0 and x <= 0
    c2 = check_joint_feasibility(
        ObjectSpec("a", (_field("x", "x", lo=0.0, hi=1.0, strict_lower=True),)),
        ObjectSpec("b", (_field("x", "x", lo=-1.0, hi=0.0),)),
        (("x", "x"),),
    )
    assert c2.feasible is False

    # x > 0, y > 0, x + y <= 0
    c3 = check_joint_feasibility(
        ObjectSpec(
            "a",
            (
                _field("x", "x", lo=0.0, hi=1.0, strict_lower=True),
                _field("y", "y", lo=0.0, hi=1.0, strict_lower=True),
            ),
        ),
        ObjectSpec(
            "b",
            (_field("x", "x", lo=-1.0, hi=1.0), _field("y", "y", lo=-1.0, hi=1.0)),
            linear_constraints=(LinearConstraint((("x", 1.0), ("y", 1.0)), "<=", 0.0),),
        ),
        (("x", "x"), ("y", "y")),
    )
    assert c3.feasible is False

    # integer 2x == 1
    c4 = check_joint_feasibility(
        ObjectSpec("a", (_field("x", "x", kind="integer", lo=0.0, hi=2.0),)),
        ObjectSpec(
            "b",
            (_field("x", "x", kind="integer", lo=0.0, hi=2.0),),
            linear_constraints=(LinearConstraint((("x", 2.0),), "==", 1.0),),
        ),
        (("x", "x"),),
    )
    assert c4.feasible is False

    # boolean 3x == 2
    c5 = check_joint_feasibility(
        ObjectSpec("a", (_field("x", "x", kind="boolean", lo=0.0, hi=1.0),)),
        ObjectSpec(
            "b",
            (_field("x", "x", kind="boolean", lo=0.0, hi=1.0),),
            linear_constraints=(LinearConstraint((("x", 3.0),), "==", 2.0),),
        ),
        (("x", "x"),),
    )
    assert c5.feasible is False


def test_optional_recipient_fields_matrix():
    # Required compatible + optional conflicting -> binds required only
    donor_conflict = ObjectSpec(
        "d_conflict",
        (_field("x", "req", lo=0.0, hi=1.0), _field("y", "opt", lo=0.0, hi=0.0)),
    )
    recip_req_opt = ObjectSpec(
        "r_req_opt",
        (
            _field("x", "req", lo=0.0, hi=1.0, required=True),
            _field("y", "opt", lo=5.0, hi=6.0, required=False),
        ),
    )
    rep1 = match_object_interfaces(donor_conflict, recip_req_opt)
    assert rep1.matched_bindings == (("x", "x"),)
    assert rep1.unfilled_required == ()
    assert rep1.all_required_filled is True
    assert check_joint_feasibility(donor_conflict, recip_req_opt, rep1.matched_bindings).feasible is True

    # Required compatible + optional compatible -> binds both
    donor_compat = ObjectSpec(
        "d_compat",
        (_field("x", "req", lo=0.0, hi=1.0), _field("y", "opt", lo=5.5, hi=6.0)),
    )
    rep2 = match_object_interfaces(donor_compat, recip_req_opt)
    assert rep2.matched_bindings == (("x", "x"), ("y", "y"))
    assert rep2.unfilled_required == ()
    assert rep2.all_required_filled is True
    assert check_joint_feasibility(donor_compat, recip_req_opt, rep2.matched_bindings).feasible is True

    # Optional-only conflicting with multiple donors -> unfilled_required == (), all_required_filled is False
    multi_donors = ObjectSpec(
        "d_multi",
        (_field("a", "opt", lo=0.0, hi=0.0), _field("b", "opt", lo=0.0, hi=0.0)),
    )
    opt_only = ObjectSpec(
        "r_opt_only",
        (_field("y", "opt", lo=5.0, hi=5.0, required=False),),
    )
    rep3 = match_object_interfaces(multi_donors, opt_only)
    assert rep3.unfilled_required == ()
    assert rep3.all_required_filled is False
    assert rep3.matched_bindings == ()


# --------------------------------------------------------------------------- #
# 3. Crossover and mutation lineage adversarial checks
# --------------------------------------------------------------------------- #
def test_crossover_multihop_double_nested_and_tampering_checks():
    g = _model("G")
    d = mutate_addition(
        g,
        "D",
        added_morphism=MorphismSpec("extra", "dst", "out2", "out.x = in.x", "derived", "p_extra"),
        extra_objects=(_obj("out2", "extra_val"),),
    )
    r = _model("R")
    x = mutate_crossover(
        r,
        d,
        "X",
        ("step",),
        entry_map=MorphismSpec("xe", "dst", "src", "out.x = in.x", "derived", "p_xe"),
        exit_map=MorphismSpec("xx", "dst", "dst", "out.x = in.x", "derived", "p_xx"),
    )
    parents = {"G": g, "D": d, "R": r}
    assert fault_check_mutation(x, parents) == []
    assert any(m.morphism_id == "D__step" and m.retained_from == "G" for m in x.morphisms)

    # Double-nested crossover: G -> D1 -> D2 -> X_nested with colliding morphism ids at each hop
    r1 = _model("R1")
    d1 = mutate_crossover(
        r1,
        g,
        "D1",
        ("step",),
        entry_map=MorphismSpec("e1", "dst", "src", "out.x = in.x", "derived", "pe1"),
        exit_map=MorphismSpec("x1", "dst", "dst", "out.x = in.x", "derived", "px1"),
    )
    r2_base = _model("R2_base")
    r2 = mutate_crossover(
        r2_base,
        g,
        "R2",
        ("step",),
        entry_map=MorphismSpec("e2b", "dst", "src", "out.x = in.x", "derived", "pe2b"),
        exit_map=MorphismSpec("x2b", "dst", "dst", "out.x = in.x", "derived", "px2b"),
    )
    d2 = mutate_crossover(
        r2,
        d1,
        "D2",
        ("G__step",),
        entry_map=MorphismSpec("e2", "dst", "G__src", "out.x = in.x", "derived", "pe2"),
        exit_map=MorphismSpec("x2", "G__dst", "dst", "out.x = in.x", "derived", "px2"),
    )
    r3_sib = _model("R3_sib")
    r3_pre = mutate_crossover(
        r3_sib,
        g,
        "R3_pre",
        ("step",),
        entry_map=MorphismSpec("e3p", "dst", "src", "out.x = in.x", "derived", "pe3p"),
        exit_map=MorphismSpec("x3p", "dst", "dst", "out.x = in.x", "derived", "px3p"),
    )
    r3 = mutate_crossover(
        r3_pre,
        d1,
        "R3",
        ("G__step",),
        entry_map=MorphismSpec("e3r", "dst", "G__src", "out.x = in.x", "derived", "pe3r"),
        exit_map=MorphismSpec("x3r", "G__dst", "dst", "out.x = in.x", "derived", "px3r"),
    )
    x_nested = mutate_crossover(
        r3,
        d2,
        "X_nested",
        ("D1__G__step",),
        entry_map=MorphismSpec("e3", "dst", "D1__G__src", "out.x = in.x", "derived", "pe3"),
        exit_map=MorphismSpec("x3", "D1__G__dst", "dst", "out.x = in.x", "derived", "px3"),
    )
    nested_parents = {
        "G": g,
        "R1": r1,
        "D1": d1,
        "R2_base": r2_base,
        "R2": r2,
        "D2": d2,
        "R3_sib": r3_sib,
        "R3_pre": r3_pre,
        "R3": r3,
    }
    assert fault_check_mutation(x_nested, nested_parents) == []
    assert any(m.morphism_id == "D2__D1__G__step" and m.retained_from == "G" for m in x_nested.morphisms)

    # Tampering with renamed retained law expression triggers P4
    bad_law = replace(
        x,
        morphisms=tuple(
            replace(m, law_expr="out.x = 0.5") if m.morphism_id == "D__step" else m
            for m in x.morphisms
        ),
    )
    assert any("P4:" in issue for issue in fault_check_mutation(bad_law, parents))

    # Tampering with domain bounds on a renamed retained object triggers P4
    bad_bounds = replace(
        x,
        objects=tuple(
            replace(o, fields=(_field(lo=0.25, hi=1.0),), witness=(("x", 0.25),))
            if o.object_id == "D__src"
            else o
            for o in x.objects
        ),
    )
    assert any("P4:" in issue for issue in fault_check_mutation(bad_bounds, parents))

    # Stripping retained_from while reusing parent domain_proof_id on altered law triggers P5
    stripped_p5 = replace(
        x,
        morphisms=tuple(
            replace(m, retained_from=None, law_expr="out.x = 0.5") if m.morphism_id == "D__step" else m
            for m in x.morphisms
        ),
    )
    assert any("P5:" in issue for issue in fault_check_mutation(stripped_p5, parents))


# --------------------------------------------------------------------------- #
# 4. Custody and evidence adversarial checks
# --------------------------------------------------------------------------- #
@LIVE_LEAN
def test_custody_multi_receipt_int_keys_and_tampering_controls(tmp_path):
    mech = _model("custody_adv", expr="out.x = in.x")
    mpath = tmp_path / "custody_adv.mechanism.json"
    mpath.write_text(mechanism_to_json(mech), encoding="utf-8")

    rec_mod = _load_receipt_module()
    h_tape = rec_mod.sha256_bytes(b"tape-state")
    h_holo = rec_mod.sha256_bytes(b"holo-state")
    tape_receipt = rec_mod.build_receipt("tape", "xor_roundtrip", h_tape, h_tape)
    holo_receipt = rec_mod.build_receipt("holo_weights", "borrow_return", h_holo, h_holo)

    payload = {
        "tape_receipt": tape_receipt,
        "nested": {"holo_receipt": holo_receipt},
        "buckets": {2: {10: 1, 2: 2}, 10: 3},
    }
    sealed = certify_mechanism_with_evidence(
        mpath,
        payload,
        numerical_tests=(NumericalTestSpec("t1", "exact", lambda: 1, 1, rel_tol=0),),
    )
    ev_path = tmp_path / "evidence_multi.json"
    ev_path.write_text(json.dumps(sealed), encoding="utf-8")
    assert audit_evidence_file(ev_path) == []

    # Duplicate key collision after int->str normalization raises ValueError
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        certify_mechanism_with_evidence(mpath, {"buckets": {2: "a", "2": "b"}})

    # Symlinked evidence file is rejected by audit_evidence_file
    symlink_ev = tmp_path / "evidence_symlink.json"
    symlink_ev.symlink_to(ev_path)
    sym_errs = audit_evidence_file(symlink_ev)
    assert sym_errs
    assert any("FG-REC-001" in err for err in sym_errs)

    # Path traversal in formalgen_certification.mechanism_file is rejected
    trav_data = json.loads(ev_path.read_text(encoding="utf-8"))
    trav_data["formalgen_certification"]["mechanism_file"] = "../evil.mechanism.json"
    trav_path = tmp_path / "evidence_traversal.json"
    trav_path.write_text(json.dumps(trav_data), encoding="utf-8")
    trav_errs = audit_evidence_file(trav_path)
    assert trav_errs
    assert any("FG-REC-001" in err for err in trav_errs)

    # Corrupted nested receipt fails FG-REC-001
    bad_nested = json.loads(ev_path.read_text(encoding="utf-8"))
    bad_nested["nested"]["holo_receipt"]["receipt_hash"] = "0" * 64
    bad_nested_path = tmp_path / "evidence_bad_nested.json"
    bad_nested_path.write_text(json.dumps(bad_nested), encoding="utf-8")
    nested_errs = audit_evidence_file(bad_nested_path)
    assert any("FG-REC-001" in err for err in nested_errs)

    # Corrupted top-level payload rolls back valid_receipts to 0 in audit_evidence_paths
    bad_payload = json.loads(ev_path.read_text(encoding="utf-8"))
    bad_payload["buckets"]["2"]["10"] = 999
    bad_payload_path = tmp_path / "evidence_bad_payload.json"
    bad_payload_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    summary = audit_evidence_paths([bad_payload_path])
    assert summary["valid_receipts"] == 0
    assert summary["invalid_receipts"]


# --------------------------------------------------------------------------- #
# 5. Lean certifier adversarial edge cases
# --------------------------------------------------------------------------- #
@LIVE_LEAN
def test_lean_certifier_raw_string_bypasses_and_compiler_output_warnings():
    header = "set_option autoImplicit false\n"

    # Raw strings with multiple hashes, escaped-looking quotes, and multiline bodies before sorry/axiom
    multi_hash_sorry = (
        header
        + 'def s1 : String := r###"a"##b"###\n'
        + "theorem t1 : (1 : Nat) = 2 := by sorry\n"
    )
    assert any("sorry" in err for err in audit_lean_certificate(multi_hash_sorry))

    escaped_quote_axiom = (
        header
        + 'def s2 : String := r#"\\"#\n'
        + 'def s2b : String := r#"a\\"b"#\n'
        + "axiom bad_ax : False\n"
    )
    assert any("axiom" in err for err in audit_lean_certificate(escaped_quote_axiom))

    multiline_raw_sorry = (
        header
        + 'def s3 : String := r##"first line\n"inner"\nthird line"##\n'
        + "theorem t2 : False := by sorry\n"
    )
    assert any("sorry" in err for err in audit_lean_certificate(multiline_raw_sorry))

    # Positive control: forbidden words strictly inside a raw string do not trigger audit failure
    clean_raw = (
        header
        + 'def s_ok : String := r###"sorry"##axiom"###\n'
        + "theorem ok : (1 : Nat) = 1 := by rfl\n"
    )
    assert audit_lean_certificate(clean_raw) == []

    # Unused variable warning emitted by Lean fails certify_lean_source closed with LEAN_KERNEL_OUTPUT
    warn_src = header + "theorem warn_unused (n : Nat) : (1 : Nat) = 1 := by rfl\n"
    warn_res = certify_lean_source(warn_src)
    assert warn_res.passed is False
    assert warn_res.status == "failed"
    assert any("LEAN_KERNEL_OUTPUT" in err for err in warn_res.audit_errors)

    # #eval output emitted on stdout fails certify_lean_source closed with LEAN_KERNEL_OUTPUT
    eval_src = header + "#eval 1 + 1\ntheorem ok_eval : (1 : Nat) = 1 := by rfl\n"
    eval_res = certify_lean_source(eval_src)
    assert eval_res.passed is False
    assert eval_res.status == "failed"
    assert any("LEAN_KERNEL_OUTPUT" in err for err in eval_res.audit_errors)


# --------------------------------------------------------------------------- #
# 6. Pristine hardening: keywords/collisions, strict Python API, substitution
#    cardinality, lp_solve_count, verify_lean audit, and nested dir exclusion.
# --------------------------------------------------------------------------- #
@LIVE_LEAN
def test_lean_keyword_and_colliding_identifiers_compile_cleanly():
    from formalgen.lean_certifier import generate_mechanism_lean

    src = ObjectSpec(
        "a-b",
        (
            _field("end", "end_val"),
            _field("fun", "fun_val"),
            _field("where", "where_val"),
            _field("opaque", "opaque_val"),
            _field("\u03bb", "lambda_val"),
            _field("\u03bc", "mu_val"),
        ),
        witness=(("end", 0.0), ("fun", 0.0), ("where", 0.0), ("opaque", 0.0), ("\u03bb", 0.0), ("\u03bc", 0.0)),
    )
    dst = ObjectSpec(
        "a_b",
        (_field("theorem", "thm_val"),),
        witness=(("theorem", 0.0),),
    )
    mech = MechanismRecord(
        "kw_and_collide",
        "Keyword and collision safety",
        "TEST",
        "synthetic:kw",
        (src, dst),
        (MorphismSpec("match", "a-b", "a_b", "out.theorem = 0", "derived", "p_kw"),),
        "a-b",
        "a_b",
        predeclared_test_criteria=("compiles cleanly in Lean",),
    )
    lean_src, _ = generate_mechanism_lean(mech)
    res = certify_lean_source(lean_src)
    assert res.passed and res.status == "lean_kernel_verified", (res.audit_errors, res.compiler_output)


@LIVE_LEAN
def test_pipeline_require_equations_api_and_skeleton_vs_point_fields():
    pipe = FormalGenPipeline()
    prose = _model("prose_api", expr="empirical prose law")
    # Strict by default: prose-only verified mechanism fails registration without explicit opt-out.
    rec_strict = pipe.register_mechanism(prose)
    assert not rec_strict.accepted
    assert rec_strict.lean_certification["skeleton_status"] == "lean_kernel_verified"
    assert rec_strict.lean_certification["point_status"] == "not_run"
    assert rec_strict.lean_certification["equation_witness_verified"] is False

    draft = replace(prose, mechanism_id="prose_draft_api", verification_tier="draft")
    rec_draft = pipe.register_mechanism(draft)
    assert rec_draft.accepted

    exact = _model("exact_api", expr="out.x = in.x")
    rec_exact = pipe.register_mechanism(exact)
    assert rec_exact.accepted and rec_exact.lean_certification["equation_witness_verified"] is True

    # Strict by default: chain with any opaque law fails certification without explicit opt-out.
    chain_fail = pipe.certify_chain(["prose_draft_api", "exact_api"])
    assert not chain_fail["certified"]
    assert "opaque laws" in (chain_fail["reason"] or "")


def test_substitution_multi_law_tampering_rejected():
    from formalgen import mutate_substitution

    o0, o1, o2 = _obj("o0", "v0"), _obj("o1", "v1"), _obj("o2", "v2")
    parent = MechanismRecord(
        "sub_parent",
        "Two-step parent",
        "TEST",
        "synthetic:sub",
        (o0, o1, o2),
        (
            MorphismSpec("m1", "o0", "o1", "out.x = in.x", "derived", "p1"),
            MorphismSpec("m2", "o1", "o2", "out.x = in.x", "derived", "p2"),
        ),
        "o0",
        "o2",
        predeclared_test_criteria=("ok",),
    )
    good = mutate_substitution(
        parent,
        "sub_good",
        "m1",
        MorphismSpec("m1_new", "o0", "o1", "out.x = 0", "derived", "p1_new"),
    )
    assert fault_check_mutation(good, {"sub_parent": parent}) == []

    # Altering BOTH laws while still claiming mutation_operator="substitution" must trigger M4.
    both_changed = replace(
        good,
        morphisms=(
            good.morphisms[0],
            MorphismSpec("m2_also_new", "o1", "o2", "out.x = 1", "derived", "p2_new"),
        ),
    )
    issues = fault_check_mutation(both_changed, {"sub_parent": parent})
    assert any("M4:" in issue for issue in issues), issues


def test_lp_solve_count_tracks_multi_binding_and_invalid_constraint_raises_value_error():
    from formalgen import CompositionalGraph

    donor = ObjectSpec(
        "d",
        (
            _field("a", "sig", lo=0.0, hi=2.0),
            _field("b", "sig", lo=0.0, hi=2.0),
            _field("extra", "only_in_d", lo=0.0, hi=1.0),
        ),
        linear_constraints=(LinearConstraint((("a", 1.0),), "==", 0.0),),
    )
    recip = ObjectSpec(
        "r",
        (_field("x", "sig", lo=0.0, hi=2.0),),
        linear_constraints=(LinearConstraint((("x", 1.0),), ">=", 1.0),),
    )
    m1 = _model("m_multi", src=_obj("s0", "other"), dst=donor)
    m2 = _model("m_recv", src=recip, dst=_obj("t0", "other2"))
    bench = CompositionalGraph([m1, m2]).benchmark_pruning()
    assert bench["feasibility_checks"] == 1
    assert bench["lp_solve_count"] > bench["feasibility_checks"]

    bad_obj = ObjectSpec("bad", (_field("x", "x"),), linear_constraints=(LinearConstraint((("missing", 1.0),), "==", 0.0),))
    with pytest.raises(ValueError, match="unknown field"):
        check_joint_feasibility(bad_obj, _obj("ok", "x"), (("x", "x"),))


@LIVE_LEAN
def test_audit_verify_lean_catches_forged_prose_seal_and_tracks_external_upstream(tmp_path):
    import cli as fg_cli
    from formalgen import audit_theory_directory
    from formalgen.lean_certifier import generate_mechanism_lean
    from formalgen.pipeline import evidence_receipt, registration_receipt, source_review
    from formalgen.schema import sha256_record

    mech = _model("forged_prose", expr="unmeasured prose law")
    mpath = tmp_path / "forged_prose.mechanism.json"
    mpath.write_text(mechanism_to_json(mech), encoding="utf-8")

    # Forge an unkeyed seal asserting lean_kernel_verified for a verified prose-only record
    # with a dangling upstream hash.
    review = source_review(mech)
    _, lock = generate_mechanism_lean(mech)
    lean = {"status": "lean_kernel_verified", "lock_sha256": lock}
    upstream = "a" * 64
    reg = registration_receipt(mech, review, lean, [], upstream)
    clean = {"measured_value": 42}
    ev_rcpt = evidence_receipt(mech, mpath, sha256_record(clean), reg["receipt_hash"], lean, [], None)
    forged = {
        **clean,
        "formalgen_certification": {
            "mechanism_id": mech.mechanism_id,
            "mechanism_file": mpath.name,
            "accepted": True,
            "record_sha256": mech.sha256(),
            "lean_status": "lean_kernel_verified",
            "lean_lock_sha256": lock,
            "mechanism_receipt_hash": reg["receipt_hash"],
            "upstream_receipt_hash": upstream,
            "numerical_results": [],
        },
        "receipt": ev_rcpt,
    }
    ev_path = tmp_path / "evidence_forged.json"
    ev_path.write_text(json.dumps(forged), encoding="utf-8")

    # Offline unkeyed check detects accidental edits, not a recomputed reseal;
    # directory audit emits FG-REC-005 advisory for the unresolved upstream link.
    assert audit_evidence_file(ev_path) == []
    offline_dir = audit_theory_directory(tmp_path, [mech])
    assert any("FG-REC-005" in adv for adv in offline_dir["advisories"])
    assert offline_dir["evidence_custody"]["external_upstream"] == [str(ev_path)]

    # Live Lean audit fails closed on the forged verified prose-only seal.
    live_errs = audit_evidence_file(ev_path, verify_lean=True)
    assert any("equation witness missing" in err for err in live_errs), live_errs
    code, payload = fg_cli.run_audit(str(tmp_path), strict=True, verify_lean=True)
    assert code == 1 and payload["verify_lean"] is True and not payload["passed"]


@LIVE_LEAN
def test_nested_directory_exclusion_prevents_double_audit(tmp_path):
    from formalgen import audit_theory_directory

    parent_mech = _model("parent_m", expr="out.x = in.x")
    child_mech = _model("child_m", expr="out.x = in.x")
    child_dir = tmp_path / "sub"
    child_dir.mkdir()
    pm = tmp_path / "parent_m.mechanism.json"
    cm = child_dir / "child_m.mechanism.json"
    pm.write_text(mechanism_to_json(parent_mech), encoding="utf-8")
    cm.write_text(mechanism_to_json(child_mech), encoding="utf-8")
    (tmp_path / "evidence_parent.json").write_text(
        json.dumps(certify_mechanism_with_evidence(pm, {"ok": 1})), encoding="utf-8"
    )
    (child_dir / "evidence_child.json").write_text(
        json.dumps(certify_mechanism_with_evidence(cm, {"ok": 2})), encoding="utf-8"
    )
    full_scan = audit_theory_directory(tmp_path, [parent_mech])
    assert full_scan["evidence_custody"]["files_scanned"] == 2
    dedup_scan = audit_theory_directory(tmp_path, [parent_mech], exclude_dirs=[child_dir])
    assert dedup_scan["evidence_custody"]["files_scanned"] == 1
    assert dedup_scan["evidence_custody"]["verified_seals"] == 1
