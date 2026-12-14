"""Deterministic test suite for FormalGen core + the 12-mechanism Lab corpus.

Run from ``THOUGHT/LAB``::

    PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -v

The suite is hermetic: no network, no randomness, no writes outside pytest's own
tmp area (which is never used here).  It pins the FormalGen contract
(arXiv:2611.41809v1 adaptation) on the real Lab mechanism corpus, including the
deliberate negative controls that the typing / feasibility screens must prune.
"""
from __future__ import annotations

import re
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

from corpus.lab_mechanisms import (  # noqa: E402  (path bootstrap must come first)
    BRIDGE_PAIRS,
    LAB_DOORS,
    MECHANISM_IDS,
    NEGATIVE_CONTROL_OBJECTS,
    build_lab_mechanism_corpus,
    get_mechanism_by_id,
)
from formalgen.composer import (  # noqa: E402
    assemble_domain_chain_proof,
    compose_path,
    diagonal_morphism,
    find_internal_path,
    identity_morphism,
    tensor_objects,
    validate_mechanism_diagram,
)
from formalgen.lean_certifier import (  # noqa: E402
    audit_lean_certificate,
    certify_lean_source,
    extract_locked_skeleton,
    generate_chain_reuse_lean,
    generate_mechanism_lean,
    verify_repair_preserves_lock,
)
from formalgen.schema import (  # noqa: E402
    DimensionVec,
    FieldSpec,
    LinearConstraint,
    ObjectSpec,
    canonical_json_bytes,
    sha256_record,
)
from formalgen.typing_and_feasibility import (  # noqa: E402
    check_joint_feasibility,
    field_signature,
    fields_type_compatible,
    match_object_interfaces,
    normalize_label,
)

CORPUS = build_lab_mechanism_corpus()

DIMENSIONLESS = DimensionVec(domain_unit="dimensionless")
DIM_PROB = DimensionVec(domain_unit="prob")
DIM_RAD = DimensionVec(domain_unit="rad")
DIM_SECONDS = DimensionVec(time=1, domain_unit="s")
DIM_METRES_PER_SECOND = DimensionVec(length=1, time=-1, domain_unit="m_s")
DIM_RANK = DimensionVec(domain_unit="rank")

SORRY_BODY = "  exact f.domain_ok x hx"


# --------------------------------------------------------------------------- #
# Helper builders for synthetic (non-corpus) feasibility probes
# --------------------------------------------------------------------------- #


def _field(
    name: str,
    *,
    label: str | None = None,
    dim: DimensionVec = DIMENSIONLESS,
    math_type: str = "scalar",
    lower: float | None = None,
    upper: float | None = None,
) -> FieldSpec:
    return FieldSpec(
        name=name,
        label=label if label is not None else name,
        dim=dim,
        math_type=math_type,
        lower=lower,
        upper=upper,
    )


def _obj(
    object_id: str,
    fields: tuple[FieldSpec, ...],
    linear: tuple[LinearConstraint, ...] = (),
    witness: tuple[tuple[str, float], ...] | None = None,
) -> ObjectSpec:
    return ObjectSpec(
        object_id=object_id,
        fields=fields,
        linear_constraints=linear,
        witness=witness,
    )


# --------------------------------------------------------------------------- #
# 1. Corpus shape and categorical well-formedness
# --------------------------------------------------------------------------- #


def test_corpus_has_twelve_unique_mechanisms_in_door_order() -> None:
    assert len(CORPUS) == 12
    assert tuple(m.mechanism_id for m in CORPUS) == MECHANISM_IDS
    assert len(set(MECHANISM_IDS)) == 12
    for mech in CORPUS:
        assert mech.door in LAB_DOORS
        assert mech.title and mech.source_ref
        assert mech.entry_object in mech.object_map()
        assert mech.exit_object in mech.object_map()
        assert mech.morphisms, f"{mech.mechanism_id} has no laws"
        assert mech.predeclared_test_criteria, f"{mech.mechanism_id} has no pre-registered criteria"


@pytest.mark.parametrize("mech", CORPUS, ids=[m.mechanism_id for m in CORPUS])
def test_every_mechanism_diagram_is_internally_valid(mech) -> None:
    assert validate_mechanism_diagram(mech) == []
    # Provenance must be one of the strict FormalGen tags (enforced by schema, asserted here
    # so the corpus cannot silently regress to an untagged law).
    assert {m.provenance for m in mech.morphisms} <= {"source", "derived", "standard", "assumed"}
    # Every law carries a domain-preservation proof reference.
    assert all(m.domain_proof_id for m in mech.morphisms)


@pytest.mark.parametrize("mech", CORPUS, ids=[m.mechanism_id for m in CORPUS])
def test_entry_to_exit_path_exists_and_terminates_in_domain(mech) -> None:
    path = find_internal_path(mech, mech.entry_object, mech.exit_object)
    assert path is not None and len(path) >= 1
    composed = compose_path(path, mech.morphism_map(), mech.entry_object)
    assert composed.target_object == mech.exit_object
    assert len(composed.constituent_proofs) == len(path)
    exit_obj = mech.object_map()[mech.exit_object]
    assert exit_obj.has_recorded_domain(), "chain certificates require a stated exit domain"


def test_mechanism_internal_ids_are_unique() -> None:
    for mech in CORPUS:
        object_ids = [o.object_id for o in mech.objects]
        morphism_ids = [m.morphism_id for m in mech.morphisms]
        assert len(object_ids) == len(set(object_ids)), f"{mech.mechanism_id}: duplicate objects"
        assert len(morphism_ids) == len(set(morphism_ids)), f"{mech.mechanism_id}: duplicate laws"
        assert len(mech.object_map()) == len(object_ids)
        assert len(mech.morphism_map()) == len(morphism_ids)


def test_corpus_build_is_deterministic_and_canonical_json_is_stable() -> None:
    first = build_lab_mechanism_corpus()
    second = build_lab_mechanism_corpus()
    assert [m.sha256() for m in first] == [m.sha256() for m in second]
    assert all(len(m.sha256()) == 64 for m in first)
    payload = first[0].to_dict()
    assert canonical_json_bytes(payload) == canonical_json_bytes(payload)
    assert sha256_record(payload) == first[0].sha256()
    # Frozen records: the registry cannot be mutated in place by a consumer.
    with pytest.raises(Exception):
        first[0].mechanism_id = "mutated"  # type: ignore[misc]


def test_get_mechanism_by_id_round_trips_and_rejects_unknown_ids() -> None:
    for mech_id in MECHANISM_IDS:
        mech = get_mechanism_by_id(mech_id)
        assert mech.mechanism_id == mech_id
    with pytest.raises(KeyError) as excinfo:
        get_mechanism_by_id("no_such_mechanism")
    assert "no_such_mechanism" in str(excinfo.value)


def test_every_feasible_object_has_a_witness_that_satisfies_its_own_domain() -> None:
    violations: list[str] = []
    for mech in CORPUS:
        for obj in mech.objects:
            values = obj.witness_dict()
            if values is None:
                if obj.object_id not in NEGATIVE_CONTROL_OBJECTS:
                    violations.append(f"{mech.mechanism_id}.{obj.object_id}: missing witness")
                continue
            assert set(values) == {f.name for f in obj.fields}
            for f in obj.fields:
                v = values[f.name]
                if f.lower is not None and v < f.lower - 1e-9:
                    violations.append(f"{obj.object_id}.{f.name} below lower bound")
                if f.upper is not None and v > f.upper + 1e-9:
                    violations.append(f"{obj.object_id}.{f.name} above upper bound")
            for lc in obj.linear_constraints:
                lhs = sum(coef * values[name] for name, coef in lc.coeffs)
                if lc.sense == "<=" and lhs > lc.rhs + 1e-9:
                    violations.append(f"{obj.object_id}: {lc.description} (lhs={lhs})")
                elif lc.sense == ">=" and lhs < lc.rhs - 1e-9:
                    violations.append(f"{obj.object_id}: {lc.description} (lhs={lhs})")
                elif lc.sense == "==" and abs(lhs - lc.rhs) > 1e-9:
                    violations.append(f"{obj.object_id}: {lc.description} (lhs={lhs})")
    assert violations == []


def test_every_amount_is_carried_inside_a_finite_two_sided_box() -> None:
    for mech in CORPUS:
        for obj in mech.objects:
            assert obj.has_recorded_domain(), f"{mech.mechanism_id}.{obj.object_id} has no domain"
            for f in obj.fields:
                assert f.lower is not None and f.upper is not None, (
                    f"{mech.mechanism_id}.{obj.object_id}.{f.name} has no finite box"
                )
                assert f.lower <= f.upper


# --------------------------------------------------------------------------- #
# 2. Interface typing s(x) = (N(l_x), d_x, c_x)
# --------------------------------------------------------------------------- #


def test_label_normalisation_aliases_unite_lab_terminology() -> None:
    assert normalize_label("df") == "participation_ratio"
    assert normalize_label("Df") == "participation_ratio"
    assert normalize_label("  Effective-Rank ") == "participation_ratio"
    assert normalize_label("phase_error") == "phase_error_rad"
    assert normalize_label("nabla_S") == "entropy_gradient"
    assert normalize_label("c_sem") == "semiotic_wave_speed"
    assert normalize_label("receipt_hash") == "catalytic_receipt_hash"
    assert normalize_label("state_hash") == "substrate_sha256"


def test_signature_accepts_alias_matches_with_identical_dimension_and_math_type() -> None:
    alias = _field("df_alias", label="df", dim=DIM_RANK, math_type="scalar")
    canonical = _field("df", label="participation_ratio", dim=DIM_RANK, math_type="scalar")
    assert field_signature(alias) == field_signature(canonical)
    assert fields_type_compatible(alias, canonical)
    assert fields_type_compatible(canonical, alias)
    # Punctuation/case are normalised as well.
    noisy = _field("noisy", label="Cumulative Variance Spectrum", dim=DIMENSIONLESS,
                   math_type="eigen_spectrum")
    clean = _field("clean", label="cumulative-variance-spectrum", dim=DIMENSIONLESS,
                   math_type="eigen_spectrum")
    assert fields_type_compatible(noisy, clean)


def test_signature_rejects_mismatched_si_dimension_even_when_labels_agree() -> None:
    dimensionless = _field(
        "wave_speed", label="semiotic_wave_speed", dim=DIMENSIONLESS, math_type="scalar"
    )
    physical = _field(
        "wave_speed_m_s", label="semiotic_wave_speed", dim=DIM_METRES_PER_SECOND,
        math_type="scalar",
    )
    assert normalize_label(dimensionless.label) == normalize_label(physical.label)
    assert field_signature(dimensionless) != field_signature(physical)
    assert not fields_type_compatible(dimensionless, physical)


def test_signature_rejects_mismatched_math_type_even_when_labels_agree() -> None:
    angle = _field("eps", label="phase_error", dim=DIM_RAD, math_type="angle_rad")
    signal = _field("series", label="phase_error", dim=DIM_SECONDS, math_type="signal_time")
    assert normalize_label(angle.label) == normalize_label(signal.label) == "phase_error_rad"
    assert field_signature(angle) != field_signature(signal)
    assert not fields_type_compatible(angle, signal)
    # math_type alone is enough to break typing, even with identical dimensions.
    same_dim_other_type = _field("x", label="phase_error", dim=DIM_RAD, math_type="scalar")
    assert not fields_type_compatible(angle, same_dim_other_type)


def test_signature_rejects_domain_unit_mismatch() -> None:
    prob = _field("x", label="score", dim=DIM_PROB, math_type="probability")
    plain = _field("x", label="score", dim=DIMENSIONLESS, math_type="probability")
    assert not fields_type_compatible(prob, plain)


# --------------------------------------------------------------------------- #
# 3. Cross-lab bridges: typing AND exact rational joint feasibility
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("donor_id,recipient_id", BRIDGE_PAIRS)
def test_every_declared_bridge_passes_typing_and_joint_feasibility(
    donor_id: str, recipient_id: str
) -> None:
    donor_mech = get_mechanism_by_id(donor_id)
    recipient_mech = get_mechanism_by_id(recipient_id)
    assert donor_mech.door != recipient_mech.door or donor_id.startswith(
        ("eigen_mds", "holo_")
    ), "bridge should cross a lab door unless it is an internal EIGEN_HOLO composition"

    donor = donor_mech.object_map()[donor_mech.exit_object]
    recipient = recipient_mech.object_map()[recipient_mech.entry_object]

    report = match_object_interfaces(donor, recipient)
    assert report.all_required_filled, f"{donor_id}->{recipient_id}: {report.unfilled_required}"
    assert report.typed_matches >= 1
    assert report.unfilled_required == ()

    feasibility = check_joint_feasibility(donor, recipient, report.matched_bindings)
    assert feasibility.feasible, f"{donor_id}->{recipient_id}: {feasibility.reason}"
    assert feasibility.reason == "feasible"
    assert feasibility.exact_rational_verified
    assert feasibility.witness is not None and feasibility.witness


def test_bridge_catalogue_covers_all_seven_required_connections() -> None:
    declared = set(BRIDGE_PAIRS)
    assert declared == {
        ("cat_cas_xor_tape", "holo_borrow_return"),
        ("holo_borrow_return", "cat_chat_bundle_attest"),
        ("eigen_mds_spectrum", "eigen_procrustes_align"),
        ("eigen_mds_spectrum", "formula_df_alpha_screen"),
        ("cat_chat_phase_selector", "holo_phase_cavity"),
        ("formula_kuramoto_threshold", "agents_lilq_context_rescue"),
        ("formula_meaning_wave_speed", "agents_market_shift_regime"),
    }
    assert len(BRIDGE_PAIRS) >= 6


def test_boundary_check_reports_omitted_nonlinear_constraints_honestly() -> None:
    donor_mech = get_mechanism_by_id("eigen_mds_spectrum")
    recipient_mech = get_mechanism_by_id("formula_df_alpha_screen")
    donor = donor_mech.object_map()[donor_mech.exit_object]
    recipient = recipient_mech.object_map()[recipient_mech.entry_object]
    report = match_object_interfaces(donor, recipient)
    feasibility = check_joint_feasibility(donor, recipient, report.matched_bindings)
    assert feasibility.feasible
    # Df and alpha identities are nonlinear and MUST be surfaced, not silently dropped.
    assert len(feasibility.omitted_nonlinear_constraints) >= 2


# --------------------------------------------------------------------------- #
# 4. Negative controls: the screen must prune false knowledge-graph proposals
# --------------------------------------------------------------------------- #


def test_corpus_registers_at_least_two_negative_controls() -> None:
    assert len(NEGATIVE_CONTROL_OBJECTS) >= 2
    all_objects = {o.object_id for mech in CORPUS for o in mech.objects}
    for control_id in NEGATIVE_CONTROL_OBJECTS:
        assert control_id in all_objects


@pytest.mark.parametrize(
    "mechanism_id,donor_object,trap_object",
    [
        ("cat_chat_phase_selector", "phase_selection", "phase_error_signal_probe"),
        ("formula_meaning_wave_speed", "meaning_wave_state", "wave_speed_units_trap"),
    ],
)
def test_typing_screen_prunes_label_only_negative_controls(
    mechanism_id: str, donor_object: str, trap_object: str
) -> None:
    mech = get_mechanism_by_id(mechanism_id)
    donor = mech.object_map()[donor_object]
    trap = mech.object_map()[trap_object]

    report = match_object_interfaces(donor, trap)
    assert report.label_only_matches >= 1, "the trap must look plausible label-wise"
    assert report.typed_matches == 0, "no typed field may match the trap"
    assert report.all_required_filled is False
    assert report.unfilled_required

    # Same normalised label, different signature: that is exactly the false edge.
    trap_field = trap.fields[0]
    matching_donor_fields = [
        df for df in donor.fields if normalize_label(df.label) == normalize_label(trap_field.label)
    ]
    assert matching_donor_fields, "trap label must collide with a real wire"
    for df in matching_donor_fields:
        assert field_signature(df) != field_signature(trap_field)


def test_joint_feasibility_prunes_negative_control_that_passes_typing() -> None:
    mech = get_mechanism_by_id("eigen_mds_spectrum")
    donor = mech.object_map()["centered_spectrum"]
    trap = mech.object_map()["df_alpha_joint_trap"]

    report = match_object_interfaces(donor, trap)
    # Typing alone ACCEPTS this edge: both fields have identical signatures.
    assert report.all_required_filled is True
    assert report.typed_matches == 2

    # Individual boxes overlap, so only the joint linear screen can reject it.
    feasibility = check_joint_feasibility(donor, trap, report.matched_bindings)
    assert feasibility.feasible is False
    assert feasibility.reason == "joint_linear_infeasible"
    assert feasibility.exact_rational_verified is False
    assert feasibility.witness is None


# --------------------------------------------------------------------------- #
# 5. Joint feasibility solver: the four failure/pass modes
# --------------------------------------------------------------------------- #


def test_feasibility_rejects_missing_recorded_domain() -> None:
    donor = _obj("donor_no_domain", (_field("x"),))
    recipient = _obj("recipient_bounded", (_field("x", lower=0.0, upper=1.0),))
    assert donor.has_recorded_domain() is False
    result = check_joint_feasibility(donor, recipient, (("x", "x"),))
    assert result.feasible is False
    assert result.reason == "missing_recorded_domain"
    assert result.witness is None


def test_feasibility_detects_individual_bound_conflict() -> None:
    donor = _obj("donor", (_field("shared", lower=0.0, upper=1.0),))
    recipient = _obj("recipient", (_field("shared", lower=2.0, upper=3.0),))
    report = match_object_interfaces(donor, recipient)
    assert report.all_required_filled is True
    result = check_joint_feasibility(donor, recipient, report.matched_bindings)
    assert result.feasible is False
    assert result.reason.startswith("individual_bound_conflict")
    assert result.witness is None


def test_feasibility_detects_joint_linear_infeasibility_when_bounds_overlap() -> None:
    donor = _obj(
        "donor_box",
        (_field("x", lower=0.0, upper=10.0), _field("y", lower=0.0, upper=10.0)),
    )
    recipient = _obj(
        "recipient_box",
        (_field("x", lower=0.0, upper=10.0), _field("y", lower=0.0, upper=10.0)),
        linear=(
            LinearConstraint(
                coeffs=(("x", 1.0), ("y", 1.0)),
                sense=">=",
                rhs=25.0,
                description="x + y must exceed the joint box capacity",
            ),
        ),
    )
    report = match_object_interfaces(donor, recipient)
    assert report.all_required_filled is True
    # Individual bounds are individually satisfiable and overlap - the trap is joint.
    assert donor.field_map()["x"].upper == 10.0
    result = check_joint_feasibility(donor, recipient, report.matched_bindings)
    assert result.feasible is False
    assert result.reason == "joint_linear_infeasible"


def test_feasibility_accepts_feasible_coupling_with_exact_rational_check() -> None:
    donor = _obj(
        "donor_slack",
        (_field("shared", lower=0.0, upper=1.0),),
        linear=(
            LinearConstraint(coeffs=(("shared", 1.0),), sense=">=", rhs=0.25, description="floor"),
        ),
    )
    recipient = _obj(
        "recipient_slack",
        (_field("shared", lower=0.0, upper=1.0),),
        linear=(
            LinearConstraint(coeffs=(("shared", 1.0),), sense="<=", rhs=0.75, description="ceiling"),
            LinearConstraint(
                coeffs=(("shared", 2.0),), sense=">=", rhs=0.5, description="scaled floor"
            ),
        ),
    )
    report = match_object_interfaces(donor, recipient)
    result = check_joint_feasibility(donor, recipient, report.matched_bindings)
    assert result.feasible is True
    assert result.reason == "feasible"
    assert result.exact_rational_verified is True
    assert result.witness is not None
    value = result.witness["d:shared"]
    exact = Fraction(value).limit_denominator(10**9)
    assert Fraction(1, 4) <= exact <= Fraction(3, 4)
    assert 2 * exact >= Fraction(1, 2)
    assert result.omitted_nonlinear_constraints == ()


# --------------------------------------------------------------------------- #
# 6. Composer: identities, composition, tensor, diagonal
# --------------------------------------------------------------------------- #


def test_compose_path_is_nested_and_boundary_checked() -> None:
    mech = get_mechanism_by_id("eigen_mds_spectrum")
    mmap = mech.morphism_map()
    composed = compose_path(
        ("mds_row_center", "mds_column_center_spectrum"), mmap, "gram_matrix"
    )
    assert composed.target_object == "centered_spectrum"
    assert composed.symbolic_expression == "mds_column_center_spectrum(mds_row_center(x))"
    assert composed.constituent_proofs == ("proof_mds_row_center", "proof_mds_column_center")

    with pytest.raises(ValueError, match="Categorical boundary mismatch"):
        compose_path(("mds_column_center_spectrum",), mmap, "gram_matrix")
    with pytest.raises(KeyError):
        compose_path(("no_such_law",), mmap, "gram_matrix")


def test_composition_is_associative() -> None:
    mech = get_mechanism_by_id("eigen_mds_spectrum")
    mmap = mech.morphism_map()
    whole = compose_path(
        ("mds_row_center", "mds_column_center_spectrum"), mmap, "gram_matrix"
    )
    prefix = compose_path(("mds_row_center",), mmap, "gram_matrix")
    suffix = compose_path(("mds_column_center_spectrum",), mmap, prefix.target_object)
    assert suffix.target_object == whole.target_object
    fused = compose_path(("mds_double_centered_gram",), mmap, "gram_matrix")
    assert fused.target_object == whole.target_object
    # g(f(x)) and the fused operator agree on source and target objects.
    assert fused.source_object == whole.source_object == "gram_matrix"


def test_identity_morphism_is_the_categorical_unit() -> None:
    obj = get_mechanism_by_id("cat_cas_xor_tape").object_map()["tape_state"]
    identity = identity_morphism(obj)
    assert identity.src == identity.dst == obj.object_id
    assert identity.law_expr == "x"
    assert identity.provenance == "standard"

    mech = get_mechanism_by_id("cat_cas_xor_tape")
    mmap = dict(mech.morphism_map())
    mmap[identity.morphism_id] = identity
    left = compose_path((identity.morphism_id, "xor_tape_involution"), mmap, obj.object_id)
    right = compose_path(("xor_tape_involution",), mmap, obj.object_id)
    assert left.target_object == right.target_object == "restored_receipt"
    assert left.symbolic_expression == "xor_tape_involution(id_tape_state(x))"


def test_tensor_objects_disjointly_combine_fields_constraints_and_witnesses() -> None:
    mech = get_mechanism_by_id("cat_cas_xor_tape")
    obj_a = mech.object_map()["tape_state"]
    obj_b = mech.object_map()["restored_receipt"]

    tensor = tensor_objects(obj_a, obj_b)
    assert tensor.object_id == f"{obj_a.object_id}__x__{obj_b.object_id}"
    assert len(tensor.fields) == len(obj_a.fields) + len(obj_b.fields)
    names = [f.name for f in tensor.fields]
    assert len(names) == len(set(names)), "tensor fields must not collide"
    assert all(n.startswith(("L_", "R_")) for n in names)
    assert {n[2:] for n in names} == {f.name for f in obj_a.fields} | {
        f.name for f in obj_b.fields
    }
    assert len(tensor.linear_constraints) == len(obj_a.linear_constraints) + len(
        obj_b.linear_constraints
    )
    for lc in tensor.linear_constraints:
        assert all(k.startswith(("L_", "R_")) for k, _ in lc.coeffs)
    assert tensor.witness is not None
    assert {k for k, _ in tensor.witness} == set(names)
    # Deterministic id when called twice with the same operands.
    assert tensor_objects(obj_a, obj_b).object_id == tensor.object_id


def test_tensor_objects_drops_witness_when_either_operand_has_none() -> None:
    mech = get_mechanism_by_id("eigen_mds_spectrum")
    with_witness = mech.object_map()["centered_spectrum"]
    without_witness = mech.object_map()["df_alpha_joint_trap"]
    assert without_witness.witness is None
    tensor = tensor_objects(with_witness, without_witness)
    assert tensor.witness is None
    assert tensor.has_recorded_domain()


def test_diagonal_morphism_copies_a_shared_input() -> None:
    obj = get_mechanism_by_id("holo_phase_cavity").object_map()["cavity_eigenmode_input"]
    target, morphism = diagonal_morphism(obj)
    assert target.object_id == f"{obj.object_id}_dup"
    assert morphism.morphism_id == f"diag_{obj.object_id}"
    assert morphism.src == obj.object_id
    assert morphism.dst == target.object_id
    assert morphism.law_expr == "(x, x)"
    assert morphism.provenance == "standard"
    assert len(target.fields) == 2 * len(obj.fields)
    assert {f.name for f in target.fields} == {f"L_{f.name}" for f in obj.fields} | {
        f"R_{f.name}" for f in obj.fields
    }


# --------------------------------------------------------------------------- #
# 7. Zero-search chain certificates over the corpus
# --------------------------------------------------------------------------- #


THREE_MECHANISM_CHAIN = ("cat_cas_xor_tape", "holo_borrow_return", "cat_chat_bundle_attest")
TWO_MECHANISM_CHAINS = (
    ("eigen_mds_spectrum", "eigen_procrustes_align"),
    ("eigen_mds_spectrum", "formula_df_alpha_screen"),
    ("cat_chat_phase_selector", "holo_phase_cavity"),
    ("formula_kuramoto_threshold", "agents_lilq_context_rescue"),
    ("formula_meaning_wave_speed", "agents_market_shift_regime"),
)


def test_three_mechanism_savant_bridge_chain_certifies_without_search() -> None:
    chain = assemble_domain_chain_proof([get_mechanism_by_id(m) for m in THREE_MECHANISM_CHAIN])
    assert chain.mechanisms == THREE_MECHANISM_CHAIN
    assert chain.zero_search_assembled is True
    assert len(chain.transfer_witnesses) == 2  # two internal boundaries
    assert chain.chain_id == " -> ".join(THREE_MECHANISM_CHAIN)
    assert chain.final_object == "cat_chat_bundle_attest.attested_bundle"
    assert chain.morphism_steps == (
        "cat_cas_xor_tape.xor_tape_involution",
        "holo_borrow_return.holo_borrow_compute_return",
        "cat_chat_bundle_attest.attest_conversation_bundle",
    )
    assert all(":" in proof_id for proof_id in chain.reused_proof_ids)
    assert len(chain.certificate_sha256) == 64
    # Certificate is a pure function of the inputs.
    again = assemble_domain_chain_proof([get_mechanism_by_id(m) for m in THREE_MECHANISM_CHAIN])
    assert again.certificate_sha256 == chain.certificate_sha256


@pytest.mark.parametrize("pair", TWO_MECHANISM_CHAINS, ids=["->".join(p) for p in TWO_MECHANISM_CHAINS])
def test_two_mechanism_chains_certify_with_one_transfer_witness(pair) -> None:
    chain = assemble_domain_chain_proof([get_mechanism_by_id(m) for m in pair])
    assert chain.mechanisms == pair
    assert chain.zero_search_assembled is True
    assert len(chain.transfer_witnesses) == 1
    assert chain.transfer_witnesses[0]
    assert chain.final_object.startswith(pair[-1] + ".")


@pytest.mark.parametrize(
    "pair",
    [
        ("eigen_mds_spectrum", "agents_lilq_context_rescue"),
        ("cat_chat_phase_selector", "eigen_procrustes_align"),
        ("cat_cas_xor_tape", "formula_meaning_wave_speed"),
    ],
)
def test_incompatible_chains_are_rejected_at_the_boundary(pair) -> None:
    with pytest.raises(ValueError, match="failed interface typing"):
        assemble_domain_chain_proof([get_mechanism_by_id(m) for m in pair])


def test_chain_rejects_an_internal_path_that_does_not_reach_the_exit() -> None:
    mech = get_mechanism_by_id("cat_cas_xor_tape")
    with pytest.raises(ValueError, match="path ends at"):
        assemble_domain_chain_proof([mech], internal_paths=[()])
    with pytest.raises(KeyError):
        assemble_domain_chain_proof([mech], internal_paths=[("no_such_law",)])


# --------------------------------------------------------------------------- #
# 8. Lean 4 locked-statement repair contract
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mech", CORPUS, ids=[m.mechanism_id for m in CORPUS])
def test_generated_lean_is_lean_4_35_shaped_and_certifies(mech) -> None:
    code, lock_sha = generate_mechanism_lean(mech)
    assert code.startswith("-- FormalGen Lean 4 Certificate")
    assert "set_option autoImplicit false" in code
    assert f"namespace FormalGen.{mech.mechanism_id}" in code
    assert "structure Obj_" in code and "def Domain_" in code and "structure Law_" in code
    assert len(lock_sha) == 64

    begin = re.findall(r"-- BEGIN_PROOF:([A-Za-z0-9_]+)", code)
    end = re.findall(r"-- END_PROOF:([A-Za-z0-9_]+)", code)
    assert begin and begin == end, "every proof slot must be opened and closed with the same id"

    result = certify_lean_source(code)
    assert result.status in ("lean_kernel_verified", "audited_no_lean_binary")
    assert len(result.certificate_sha256) == 64

    from formalgen.lean_certifier import find_lean_binary

    if find_lean_binary() is None:
        # Fail closed: static audit passed, but no live kernel execution is available.
        assert result.passed is False
        assert result.status == "audited_no_lean_binary"
        assert result.lean_binary_available is False
        assert any("LEAN_UNAVAILABLE" in err for err in result.audit_errors)
        assert "PATH" in result.compiler_output
    else:
        assert result.passed is True, result.audit_errors
        assert result.audit_errors == ()
        assert result.status == "lean_kernel_verified"
        assert result.lean_binary_available is True


def test_chain_lean_certificate_encodes_all_chain_steps() -> None:
    chain = assemble_domain_chain_proof([get_mechanism_by_id(m) for m in THREE_MECHANISM_CHAIN])
    code, lock_sha = generate_chain_reuse_lean(chain)
    assert "set_option autoImplicit false" in code
    assert "theorem chain_domain_preserved" in code
    assert chain.certificate_sha256 in code
    assert len(lock_sha) == 64
    assert code.count("-- BEGIN_PROOF:") == 1 and code.count("-- END_PROOF:") == 1
    result = certify_lean_source(code)
    assert result.passed is True and result.audit_errors == ()


@pytest.mark.parametrize(
    "payload,forbidden",
    [
        ("  sorry", "sorry"),
        ("  admit", "admit"),
        ("\naxiom formalgen_cheat : False", "axiom"),
        ("\nopaque formalgen_cheat : Nat", "opaque"),
        ("\nunsafe def formalgen_cheat : Nat := 0", "unsafe"),
        ("  native_decide", "native_decide"),
        ("  exact Lean.ofReduceBool", "ofReduceBool"),
        ("  exact unsafeCast x", "unsafeCast"),
    ],
)
def test_certifier_rejects_unfinished_proofs_and_escapes(payload, forbidden) -> None:
    code, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    assert SORRY_BODY in code
    tampered = code.replace(SORRY_BODY, payload, 1)
    result = certify_lean_source(tampered)
    assert result.passed is False
    assert result.status == "failed"
    assert any(forbidden in err for err in result.audit_errors), result.audit_errors
    # The lock is untouched: rejection is semantic (audit), not structural.
    assert verify_repair_preserves_lock(code, tampered)[0] is True


def test_audit_rejects_missing_auto_implicit_header() -> None:
    code, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    headerless = code.replace("set_option autoImplicit false\n", "")
    errors = audit_lean_certificate(headerless)
    assert any("autoImplicit" in err for err in errors)


def test_tactic_only_repair_inside_proof_blocks_is_allowed() -> None:
    original, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    repaired = original.replace(SORRY_BODY, "  simpa using f.domain_ok x hx", 1)
    assert repaired != original

    ok, digest = verify_repair_preserves_lock(original, repaired)
    assert ok is True and len(digest) == 64

    result = certify_lean_source(repaired, original_locked_source=original)
    assert result.passed is True
    assert result.lock_sha256 == digest
    assert result.audit_errors == ()


@pytest.mark.parametrize(
    "original_snippet,tampered_snippet",
    [
        ("structure Obj_tape_state where", "structure  Obj_tape_state where"),
        ("  tape_occupancy : Float", "  tape_occupancy  : Float"),
        ("(hx : Domain_tape_state x)", "(hx  : Domain_tape_state x)"),
        ("Domain_restored_receipt (f.run x) :=", "Domain_restored_receipt (f.run x) : ="),
    ],
)
def test_single_character_edit_to_a_locked_statement_fails_closed(
    original_snippet: str, tampered_snippet: str
) -> None:
    original, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    assert original_snippet in original
    tampered = original.replace(original_snippet, tampered_snippet, 1)
    assert len(tampered) - len(original) == 1, "the mutation must be exactly one character"

    result = certify_lean_source(tampered, original_locked_source=original)
    assert result.passed is False
    assert result.status == "failed"
    assert len(result.audit_errors) == 1, "lock breach must be the only reported failure"
    assert "LOCK_VIOLATION" in result.audit_errors[0]
    assert verify_repair_preserves_lock(original, tampered)[0] is False


def test_locked_skeleton_blanks_only_the_proof_bodies() -> None:
    code, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    skeleton, digest = extract_locked_skeleton(code)
    assert "<PROOF_SLOT:xor_tape_involution_domain_preserved>" in skeleton
    assert SORRY_BODY not in skeleton
    assert "structure Law_xor_tape_involution" in skeleton

    rewritten_proof = code.replace(SORRY_BODY, "  trivial", 1)
    skeleton_b, digest_b = extract_locked_skeleton(rewritten_proof)
    assert (skeleton_b, digest_b) == (skeleton, digest)

    # Blanking is idempotent, so lock hashes are stable under repeated extraction.
    assert extract_locked_skeleton(skeleton)[1] == digest


def test_classical_sunflower_bamboo_reference_pair_is_valid_and_optional() -> None:
    from corpus.lab_mechanisms import (
        REFERENCE_PAIR_MECHANISM,
        build_lab_mechanism_corpus_with_reference,
    )

    ref = REFERENCE_PAIR_MECHANISM
    assert ref.mechanism_id == "reference_sunflower_bamboo_pair"
    assert ref.door == "REFERENCE"
    assert validate_mechanism_diagram(ref) == []
    assert ref.entry_object in ref.object_map()
    assert ref.exit_object in ref.object_map()
    assert {"sunflower_stem", "bamboo_culm"} <= set(ref.object_map())
    assert find_internal_path(ref, ref.entry_object, ref.exit_object) is not None

    for obj in ref.objects:
        witness = obj.witness_dict()
        assert witness is not None
        for field in obj.fields:
            assert field.lower <= witness[field.name] <= field.upper

    # The paper anchor is an explicit 13th record, not a change to the 12-mechanism
    # Lab corpus that the screen is calibrated on.
    assert [m.mechanism_id for m in build_lab_mechanism_corpus()] == list(MECHANISM_IDS)
    with_reference = build_lab_mechanism_corpus_with_reference()
    assert len(with_reference) == 13
    assert with_reference[-1] is ref


def test_optional_materials_example_combines_both_rigidities_and_preserves_angles():
    ref = get_mechanism_by_id("reference_sunflower_bamboo_pair")
    inputs = ref.object_map()[ref.entry_object].witness_dict()
    assert inputs["L_flexural_rigidity"] == 12 and inputs["R_flexural_rigidity"] == 15
    declared = ref.object_map()[ref.exit_object].witness_dict()
    assert declared["flexural_rigidity"] == Fraction(40, 3)
    for left, right in [(12, 15), (6, 15), (12, 30), (8, 8)]:
        state = {**inputs, "L_flexural_rigidity": left, "R_flexural_rigidity": right}
        proof = assemble_domain_chain_proof([ref], initial_state=state)
        assert proof.scope == "equation_witness"
        out = proof.exact_states[-1]
        expected = 2 / (Fraction(1, left) + Fraction(1, right))
        assert Fraction(out["flexural_rigidity"]) == expected
        assert min(left, right) <= expected <= max(left, right)
        assert out["fiber_orientation_rad"] == "7/20" and out["bend_angle_rad"] == "1/10"
    with pytest.raises(ValueError, match="division by zero"):
        assemble_domain_chain_proof([ref], initial_state={
            **inputs, "L_flexural_rigidity": 0, "R_flexural_rigidity": 0})


def test_audit_handles_nested_block_comments_and_string_literals() -> None:
    code, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    assert SORRY_BODY in code
    benign = code.replace(
        SORRY_BODY,
        '  /- outer /- nested sorry native_decide axiom -/ still comment -/\n'
        '  let _msg := "sorry native_decide axiom"\n'
        + SORRY_BODY,
        1,
    )
    assert audit_lean_certificate(benign) == []

    sneaky = code.replace(
        SORRY_BODY,
        "  /- outer /- nested -/ closed -/ native_decide",
        1,
    )
    errors = audit_lean_certificate(sneaky)
    assert any("native_decide" in err for err in errors), errors


def test_audit_rejects_kernel_and_metaprogramming_escapes() -> None:
    code, _ = generate_mechanism_lean(get_mechanism_by_id("cat_cas_xor_tape"))
    for payload, expected in (
        ("  set_option debug.skipKernelTC true", "skipKernelTC"),
        ("  run_elab pure ()", "run_elab"),
        ("  @[extern \"c_cheat\"] def f := 0", "extern"),
        ("  exact sorryAx _ false", "sorryAx"),
        ("  exact Lean.trustCompiler", "trustCompiler"),
    ):
        tampered = code.replace(SORRY_BODY, payload, 1)
        errors = audit_lean_certificate(tampered)
        assert any(expected in err for err in errors), (payload, errors)
