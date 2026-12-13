"""Curated FormalGen mechanism corpus: 12 typed Lab mechanisms plus 3 negative controls.

Every record is a hand-typed categorical string diagram ``(X, D_X) -> (Y, D_Y)``
drawn from a mechanism that actually exists in ``THOUGHT/LAB`` (or from a FORMULA
question that is explicitly registered as a *negative control*).  Nothing here is
generated: the corpus is the ground truth the FormalGen screen is calibrated on.

Design contract
---------------
* Every object records a **finite bounds box** (``FieldSpec.lower``/``upper``)
  and therefore satisfies ``ObjectSpec.has_recorded_domain()``.
* Where a relation is genuinely linear it is recorded as an explicit
  ``LinearConstraint`` (e.g. ``coherence_sigma - 0.1 * entropy_gradient >= 0``,
  ``participation_ratio >= 1``, ``critical_coupling_kc <= head_count_h``).
  Nonlinear identities (``Df = (sum lambda)^2 / sum lambda^2``) stay in
  ``law_expr`` / ``NonlinearConstraint`` and are *deliberately* excluded from the
  linear feasibility screen.
* Every feasible object carries a ``witness`` tuple that satisfies its own bounds
  and linear constraints.  Objects marked ``NEGATIVE CONTROL`` may carry
  ``witness=None`` precisely because no witness exists (that is the trap).
* Hash-valued wires (``catalytic_receipt_hash``, ``substrate_sha256``,
  ``bundle_receipt``) are carried as their normalised scalar coordinate
  ``u(h) = int(h) / 2**256 in [0, 1]`` so that a finite box exists for a
  256-bit value.  This is a representation choice, not a physical unit claim.

Cross-lab bridges (all pass interface typing ``s(x) = s(y)`` *and* exact
rational joint feasibility -- see ``BRIDGE_PAIRS``)::

    cat_cas_xor_tape            -> holo_borrow_return
    holo_borrow_return          -> cat_chat_bundle_attest
    eigen_mds_spectrum          -> eigen_procrustes_align
    eigen_mds_spectrum          -> formula_df_alpha_screen
    cat_chat_phase_selector     -> holo_phase_cavity
    formula_kuramoto_threshold  -> agents_lilq_context_rescue
    formula_meaning_wave_speed  -> agents_market_shift_regime

Negative controls (``NEGATIVE_CONTROL_OBJECTS``) exist so the typing and
joint-feasibility screens have something measurable to prune:

* ``phase_error_signal_probe`` -- label ``phase_error`` but
  ``math_type='signal_time'`` in seconds, not ``angle_rad`` in radians.
* ``wave_speed_units_trap`` -- label ``semiotic_wave_speed`` but SI dimension
  ``m/s`` instead of the dimensionless Lab field.
* ``df_alpha_joint_trap`` -- every single bound overlaps the donor, yet the joint
  linear constraint ``alpha - Df >= 7.5`` is unsatisfiable inside them.

Public API::

    build_lab_mechanism_corpus() -> list[MechanismRecord]
    get_mechanism_by_id(mech_id)  -> MechanismRecord
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from formalgen.composer import tensor_objects
from formalgen.custody import wire
from formalgen.schema import (
    CommutativityClaim,
    DimensionVec,
    FieldSpec,
    LinearConstraint,
    MechanismRecord,
    MorphismSpec,
    NonlinearConstraint,
    ObjectSpec,
)

__all__ = [
    "BRIDGE_PAIRS",
    "NEGATIVE_CONTROLS",
    "LAB_DOORS",
    "MECHANISM_IDS",
    "NEGATIVE_CONTROL_OBJECTS",
    "REFERENCE_PAIR_MECHANISM",
    "SUNFLOWER_BAMBOO_REFERENCE",
    "build_lab_mechanism_corpus",
    "build_lab_mechanism_corpus_with_reference",
    "build_reference_pair",
    "get_mechanism_by_id",
]

# --------------------------------------------------------------------------- #
# Dimension vocabulary
# --------------------------------------------------------------------------- #

D_DIMENSIONLESS = DimensionVec(domain_unit="dimensionless")
D_BITS = DimensionVec(domain_unit="bits")
D_RAD = DimensionVec(domain_unit="rad")
D_PROB = DimensionVec(domain_unit="prob")
D_RANK = DimensionVec(domain_unit="rank")
D_SPECTRAL_RANK = DimensionVec(domain_unit="spectral_rank")
D_HASH = DimensionVec(domain_unit="hash256")
D_SPECTRAL = DimensionVec(domain_unit="spectral_ratio")
D_SECONDS = DimensionVec(time=1, domain_unit="s")
D_GIB = DimensionVec(domain_unit="GiB")

PI = math.pi

LAB_DOORS: Tuple[str, ...] = ("CAT_CAS", "EIGEN_HOLO", "FORMULA", "AGENTS")

MECHANISM_IDS: Tuple[str, ...] = (
    "cat_cas_xor_tape",
    "holo_borrow_return",
    "cat_chat_bundle_attest",
    "eigen_mds_spectrum",
    "eigen_procrustes_align",
    "formula_df_alpha_screen",
    "cat_chat_phase_selector",
    "holo_phase_cavity",
    "formula_kuramoto_threshold",
    "agents_lilq_context_rescue",
    "formula_meaning_wave_speed",
    "agents_market_shift_regime",
)

BRIDGE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("cat_cas_xor_tape", "holo_borrow_return"),
    ("holo_borrow_return", "cat_chat_bundle_attest"),
    ("eigen_mds_spectrum", "eigen_procrustes_align"),
    ("eigen_mds_spectrum", "formula_df_alpha_screen"),
    ("cat_chat_phase_selector", "holo_phase_cavity"),
    ("formula_kuramoto_threshold", "agents_lilq_context_rescue"),
    ("formula_meaning_wave_speed", "agents_market_shift_regime"),
)

# (mechanism, donor object, trap object, expected rejection stage).
# These probes are within one record, outside the cross-record edge count.
NEGATIVE_CONTROLS = (
    ("cat_chat_phase_selector", "phase_selection", "phase_error_signal_probe", "typing"),
    ("formula_meaning_wave_speed", "meaning_wave_state", "wave_speed_units_trap", "typing"),
    ("eigen_mds_spectrum", "centered_spectrum", "df_alpha_joint_trap", "joint_linear_infeasible"),
)
NEGATIVE_CONTROL_OBJECTS: Tuple[str, ...] = tuple(row[2] for row in NEGATIVE_CONTROLS)

# --------------------------------------------------------------------------- #
# Small constructors (keep the mechanism bodies readable and typo-proof)
# --------------------------------------------------------------------------- #


def _f(
    name: str,
    dim: DimensionVec,
    math_type: str,
    lower: Optional[float] = None,
    upper: Optional[float] = None,
    *,
    label: Optional[str] = None,
    strict_lower: bool = False,
    strict_upper: bool = False,
    required: bool = True,
) -> FieldSpec:
    return FieldSpec(
        name=name,
        label=label if label is not None else name,
        dim=dim,
        math_type=math_type,
        lower=lower,
        upper=upper,
        strict_lower=strict_lower,
        strict_upper=strict_upper,
        required=required,
    )


def _lc(
    coeffs: Sequence[Tuple[str, float]],
    sense: str,
    rhs: float,
    description: str,
) -> LinearConstraint:
    return LinearConstraint(coeffs=tuple(coeffs), sense=sense, rhs=rhs, description=description)


def _o(
    object_id: str,
    fields: Sequence[FieldSpec],
    *,
    witness: Optional[Mapping[str, float | Fraction]] = None,
    linear: Sequence[LinearConstraint] = (),
    nonlinear: Sequence[Tuple[str, str]] = (),
    description: str = "",
) -> ObjectSpec:
    """Build an object and materialise its witness in declared field order."""
    if witness is not None:
        names = {f.name for f in fields}
        missing = [f.name for f in fields if f.name not in witness]
        extra = sorted(set(witness) - names)
        if missing or extra:
            raise ValueError(
                f"witness for {object_id!r} does not match fields "
                f"(missing={missing}, extra={extra})"
            )
        witness_tuple: Optional[Tuple[Tuple[str, float], ...]] = tuple(
            (f.name, witness[f.name] if isinstance(witness[f.name], Fraction) else float(witness[f.name])) for f in fields
        )
    else:
        witness_tuple = None
    return ObjectSpec(
        object_id=object_id,
        fields=tuple(fields),
        linear_constraints=tuple(linear),
        nonlinear_constraints=tuple(
            NonlinearConstraint(expr=expr, description=desc) for expr, desc in nonlinear
        ),
        witness=witness_tuple,
        description=description,
    )


def _m(
    morphism_id: str,
    src: str,
    dst: str,
    law_expr: str,
    provenance: str,
    domain_proof_id: str,
    *,
    assumptions: Sequence[str] = (),
    parameters: Sequence[Tuple[str, float]] = (),
    nonzero_guards: Sequence[str] = (),
    description: str = "",
) -> MorphismSpec:
    return MorphismSpec(
        morphism_id=morphism_id,
        src=src,
        dst=dst,
        law_expr=law_expr,
        provenance=provenance,
        domain_proof_id=domain_proof_id,
        assumptions=tuple(assumptions),
        parameters=tuple(parameters),
        nonzero_guards=tuple(nonzero_guards),
        description=description,
    )


def _cc(
    claim_id: str,
    src: str,
    dst: str,
    path_a: Sequence[str],
    path_b: Sequence[str],
    description: str,
) -> CommutativityClaim:
    return CommutativityClaim(
        claim_id=claim_id,
        src=src,
        dst=dst,
        path_a=tuple(path_a),
        path_b=tuple(path_b),
        description=description,
    )


# --------------------------------------------------------------------------- #
# 1. CAT_CAS -- reversible XOR tape custody
# --------------------------------------------------------------------------- #


# Exact outputs of the 256-byte custody fixture, checked again at evaluation.
_TAPE_RECEIPT = wire("b71f876a6778f83daf38a7960a02719c75bf935e7b33a21eab311c44ed9c442c")
_TAPE_SHA = wire("fd4c55f0c4808b0502e8d88b84c84f80e38b4c8cd3541c5a7a328c41b924f945")
_SLICE_SHA = wire("693e5f0f347a5d70acbb7baaab9beb988301b3e9588e32c73d7dcdfb7b2c4604")
_HOLO_RECEIPT = wire("0cbfbd0b95bc0b137994820e3388b2b43712cce0c026e4e61558f5f77572be64")
_BUNDLE_RECEIPT = wire("cfd5eb4a7d9a8619aed1ceb7a69819de5c7502518ac20ef2725f8fe5dcd7eb08")


def _cat_cas_xor_tape() -> MechanismRecord:
    tape_state = _o(
        "tape_state",
        [
            _f("tape_occupancy", D_PROB, "probability", 0.0, 1.0),
            _f("xor_entropy_bits", D_BITS, "scalar", 0.0, 16.0),
        ],
        witness={"tape_occupancy": 0.5, "xor_entropy_bits": 4.0},
        linear=[
            _lc(
                [("xor_entropy_bits", 1.0), ("tape_occupancy", -16.0)],
                "<=",
                0.0,
                "live XOR key entropy cannot exceed 16 bits times tape occupancy",
            )
        ],
        description="Pre-state of a fixed-width reversible XOR custody tape.",
    )
    restored_receipt = _o(
        "restored_receipt",
        [
            _f("catalytic_receipt_hash", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("substrate_sha256", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("xor_involution_residual", D_PROB, "probability", 0.0, 1.0),
            _f("tape_restored", D_DIMENSIONLESS, "boolean", 0.0, 1.0),
        ],
        witness={
            "catalytic_receipt_hash": _TAPE_RECEIPT,
            "substrate_sha256": _TAPE_SHA,
            "xor_involution_residual": 0.0,
            "tape_restored": 1.0,
        },
        linear=[
            _lc(
                [("xor_involution_residual", 1.0), ("tape_restored", 1.0)],
                "<=",
                1.0,
                "a tape reporting residual XOR drift cannot simultaneously claim restoration",
            )
        ],
        description=(
            "Post-state custody receipt: XOR(XOR(tape, key), key) is the identity, so the "
            "substrate digest is preserved and the catalytic receipt is engraved."
        ),
    )
    return MechanismRecord(
        mechanism_id="cat_cas_xor_tape",
        title="Reversible XOR tape custody",
        door="CAT_CAS",
        source_ref="THOUGHT/LAB/CAT_CAS/_lib (XOR tape) + _schemas/RECEIPT_SCHEMA.md",
        objects=(tape_state, restored_receipt),
        morphisms=(
            _m(
                "xor_tape_involution",
                "tape_state",
                "restored_receipt",
                "restored = XOR(XOR(tape, key), key); substrate_sha256(post) == substrate_sha256(pre)",
                "source",
                "proof_cat_cas_xor_involution",
                assumptions=("32 half-occupied 64-bit words, with a uniform choice of 16 XOR keys",),
                parameters=(("word_width_bits", 64.0),),
                description="Pure catalytic restore: the tape substrate is bit-identical after the round trip.",
            ),
        ),
        entry_object="tape_state",
        exit_object="restored_receipt",
        predeclared_test_criteria=(
            "substrate_sha256(pre) == substrate_sha256(post) bit-for-bit",
            "receipt schema is thought.catalytic_receipt.v1 with pure_catalytic == true",
        ),
    )


# --------------------------------------------------------------------------- #
# 2. EIGEN_HOLO -- .holo weight borrow / compute / return session
# --------------------------------------------------------------------------- #


def _holo_borrow_return() -> MechanismRecord:
    session_request = _o(
        "holo_session_request",
        [
            _f("catalytic_receipt_hash", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("substrate_sha256", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("borrow_fraction", D_PROB, "probability", 0.0, 1.0, required=False),
        ],
        witness={
            "catalytic_receipt_hash": _TAPE_RECEIPT,
            "substrate_sha256": _TAPE_SHA,
            "borrow_fraction": 0.25,
        },
        description=(
            "Parent custody receipt (from CAT_CAS) plus the requested fraction of .holo weights "
            "to borrow for a bounded compute window."
        ),
    )
    borrowed_state = _o(
        "holo_borrowed_state",
        [
            _f("catalytic_receipt_hash", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("weight_fingerprint", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("borrowed_gib", D_GIB, "scalar", 0.0, 512.0),
        ],
        witness={
            "catalytic_receipt_hash": _TAPE_RECEIPT,
            "weight_fingerprint": _SLICE_SHA,
            "borrowed_gib": Fraction(64, 2**30),
        },
        description="Live borrowed weight slice with its own fingerprint; the parent receipt stays engraved.",
    )
    holo_receipt = _o(
        "holo_receipt",
        [
            _f("catalytic_receipt_hash", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("weight_return_fidelity", D_PROB, "probability", 0.0, 1.0),
            _f("borrow_window_s", D_SECONDS, "scalar", 0.0, 3600.0),
            _f("weights_bit_identical", D_DIMENSIONLESS, "boolean", 0.0, 1.0),
        ],
        witness={
            "catalytic_receipt_hash": _HOLO_RECEIPT,
            "weight_return_fidelity": 1.0,
            "borrow_window_s": 120.0,
            "weights_bit_identical": 1.0,
        },
        linear=[
            _lc(
                [("weight_return_fidelity", 1.0), ("weights_bit_identical", -1.0)],
                ">=",
                0.0,
                "a bit-identical return forces unit return fidelity",
            ),
            _lc(
                [("borrow_window_s", 1.0)],
                "<=",
                3600.0,
                "the borrow window is capped at one hour",
            ),
        ],
        description=(
            ".holo return receipt: weights are returned and the child receipt carries the parent "
            "catalytic_receipt_hash (Savant Bridge 3 custody chain)."
        ),
    )
    return MechanismRecord(
        mechanism_id="holo_borrow_return",
        title=".holo weight borrow-compute-return session",
        door="EIGEN_HOLO",
        source_ref="THOUGHT/LAB/EIGEN_HOLO/holo/weights/lib/holo_receipt.py + _lib/receipt.py",
        objects=(session_request, borrowed_state, holo_receipt),
        morphisms=(
            _m(
                "holo_borrow_weights",
                "holo_session_request",
                "holo_borrowed_state",
                "W_borrowed = borrow(W, frac); fingerprint = sha256(W_borrowed)",
                "source",
                "proof_holo_borrow_weights",
                parameters=(("max_borrow_gib", 512.0),),
            ),
            _m(
                "holo_return_weights",
                "holo_borrowed_state",
                "holo_receipt",
                "W_returned = return(W_borrowed); receipt = custody(pre=W, post=W_returned)",
                "source",
                "proof_holo_return_weights",
                assumptions=("the 64-byte slice is read-only during the specified 120-second budget",),
            ),
            _m(
                "holo_borrow_compute_return",
                "holo_session_request",
                "holo_receipt",
                "fused borrow >> compute >> return, emitting one child custody receipt",
                "derived",
                "proof_holo_fused_session",
                assumptions=("the 64-byte slice is read-only during the specified 120-second budget",),
                description="Fused session used when the compute payload is atomic.",
            ),
        ),
        entry_object="holo_session_request",
        exit_object="holo_receipt",
        commutativity_claims=(
            _cc(
                "holo_fused_equals_staged",
                "holo_session_request",
                "holo_receipt",
                ("holo_borrow_compute_return",),
                ("holo_borrow_weights", "holo_return_weights"),
                "borrow >> compute >> return commutes with the fused session operator",
            ),
        ),
        predeclared_test_criteria=(
            "child receipt parent hash equals the CAT_CAS catalytic_receipt_hash",
            "borrowed weight bytes are restored bit-identically",
        ),
    )


# --------------------------------------------------------------------------- #
# 3. AGENTS/cat_chat -- Ed25519 attested conversation bundle
# --------------------------------------------------------------------------- #


def _cat_chat_bundle_attest() -> MechanismRecord:
    bundle_manifest = _o(
        "bundle_manifest",
        [
            _f("catalytic_receipt_hash", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("message_count", D_DIMENSIONLESS, "integer", 0.0, 100000.0, required=False),
        ],
        witness={"catalytic_receipt_hash": _HOLO_RECEIPT, "message_count": 42.0},
        linear=[
            _lc(
                [("message_count", 1.0)],
                ">=",
                1.0,
                "an attested bundle must contain at least one message",
            )
        ],
        description="Manifest of a frozen Section/Symbol/Message bundle, chained to the parent receipt.",
    )
    attested_bundle = _o(
        "attested_bundle",
        [
            _f("bundle_receipt", D_HASH, "receipt_hash", 0.0, 1.0),
            _f("ed25519_signature_valid", D_DIMENSIONLESS, "boolean", 0.0, 1.0),
            _f("nonce_reuse_count", D_DIMENSIONLESS, "integer", 0.0, 1.0),
        ],
        witness={
            "bundle_receipt": _BUNDLE_RECEIPT,
            "ed25519_signature_valid": 1.0,
            "nonce_reuse_count": 0.0,
        },
        linear=[
            _lc(
                [("nonce_reuse_count", 1.0), ("ed25519_signature_valid", 1.0)],
                "<=",
                1.0,
                "fixture signatures require no repeated commitment across distinct messages",
            )
        ],
        description=(
            "Attested conversation bundle: canonical JSON sealed with an Ed25519 fixture key. "
            "The bundle receipt is the terminal wire of the tape -> holo -> conversation chain."
        ),
    )
    return MechanismRecord(
        mechanism_id="cat_chat_bundle_attest",
        title="Ed25519 attested conversation bundle",
        door="AGENTS",
        source_ref="THOUGHT/LAB/AGENTS/cat_chat (bundle + trust spec) + _lib/receipt.py",
        objects=(bundle_manifest, attested_bundle),
        morphisms=(
            _m(
                "attest_conversation_bundle",
                "bundle_manifest",
                "attested_bundle",
                "bundle -> canonical JSON -> Ed25519.sign(device_key) -> bundle_receipt",
                "source",
                "proof_cat_chat_attest_bundle",
                assumptions=("the signer is a fixed public test identity for two synthetic bundles",),
                parameters=(("signature_scheme_ed25519", 1.0),),
            ),
        ),
        entry_object="bundle_manifest",
        exit_object="attested_bundle",
        predeclared_test_criteria=(
            "Ed25519 signature verifies against the device public key",
            "bundle_receipt seals the parent catalytic_receipt_hash",
        ),
        parent_mechanisms=("holo_borrow_return",),
    )


# --------------------------------------------------------------------------- #
# 4. EIGEN_HOLO -- double-centred Gram MDS spectrum
# --------------------------------------------------------------------------- #


# Exact four-point squared-distance example. The other rows are XOR permutations
# of [0, 5, 8, 9]. All row and column means coincide, so J D² J is obtained
# by subtracting the common row mean. The three nonconstant Walsh vectors
# diagonalize -J D² J / 2. C(1), Df and the exponent are derived below.
_MDS_SUM = "(out.lambda_1 + out.lambda_2 + out.lambda_3)"
_MDS_READOUT = (
    "spectrum_dimension_n = matrix_dimension_n; "
    f"cumulative_variance_spectrum = out.lambda_1 / {_MDS_SUM}; "
    f"participation_ratio = {_MDS_SUM}**2 / (out.lambda_1**2 + out.lambda_2**2 + out.lambda_3**2); "
    "power_law_alpha = loglog_ols(out.lambda_1, out.lambda_2, out.lambda_3)"
)
_DF = Fraction(121, 49)
_C1 = Fraction(6, 11)


def _eigen_mds_spectrum() -> MechanismRecord:
    gram_matrix = _o(
        "gram_matrix",
        [
            _f("matrix_dimension_n", D_DIMENSIONLESS, "integer", 2.0, 4096.0),
            _f("double_centering_residual", D_PROB, "probability", 0.0, 0.001),
            _f("d2_a", D_DIMENSIONLESS, "scalar", 0.0, 1e6),
            _f("d2_b", D_DIMENSIONLESS, "scalar", 0.0, 1e6),
            _f("d2_c", D_DIMENSIONLESS, "scalar", 0.0, 1e6),
        ],
        witness={"matrix_dimension_n": 4.0, "double_centering_residual": 0.0,
                 "d2_a": 5.0, "d2_b": 8.0, "d2_c": 9.0},
        linear=[
            _lc(
                [("matrix_dimension_n", 1.0)],
                ">=",
                2.0,
                "double centring needs at least a 2x2 Gram matrix",
            )
        ],
        description="Squared distances D²[i,j] = (0, a, b, c)[i XOR j] for the four-anchor witness.",
    )
    row_centered_gram = _o(
        "row_centered_gram",
        [
            _f("row_centering_residual", D_PROB, "probability", 0.0, 0.001),
            _f("matrix_dimension_n", D_DIMENSIONLESS, "integer", 2.0, 4096.0),
            *[_f(f"row_{k}", D_DIMENSIONLESS, "scalar", -1e6, 1e6) for k in range(4)],
        ],
        witness={"row_centering_residual": 0.0, "matrix_dimension_n": 4.0,
                 "row_0": -5.5, "row_1": -0.5, "row_2": 2.5, "row_3": 3.5},
        description="Intermediate state after subtracting the row means only.",
    )
    centered_spectrum = _o(
        "centered_spectrum",
        [
            _f("cumulative_variance_spectrum", D_SPECTRAL, "eigen_spectrum", 0.0, 1.0),
            _f("participation_ratio", D_SPECTRAL_RANK, "scalar", 1.0, 4096.0),
            _f("power_law_alpha", D_DIMENSIONLESS, "scalar", 0.0, 8.0, strict_lower=True),
            _f("spectrum_dimension_n", D_DIMENSIONLESS, "integer", 2.0, 4096.0),
            *[_f(f"lambda_{k}", D_DIMENSIONLESS, "scalar", 0.0, 1e6, strict_lower=True)
              for k in range(1, 4)],
        ],
        witness={
            "cumulative_variance_spectrum": _C1,
            "participation_ratio": _DF,
            "power_law_alpha": 1.0,
            "spectrum_dimension_n": 4.0,
            "lambda_1": 6.0, "lambda_2": 3.0, "lambda_3": 2.0,
        },
        linear=[
            _lc(
                [("participation_ratio", 1.0), ("spectrum_dimension_n", -1.0)],
                "<=",
                0.0,
                "Df = (sum lambda)^2 / sum lambda^2 is bounded above by the mode count N",
            )
        ],
        nonlinear=[
            (
                "participation_ratio == (lambda_1 + lambda_2 + lambda_3)**2 / "
                "(lambda_1**2 + lambda_2**2 + lambda_3**2)",
                "exact participation ratio; excluded from the linear screen on purpose",
            ),
            (
                "cumulative_variance_spectrum == lambda_1 / (lambda_1 + lambda_2 + lambda_3)",
                "first ordinate of the cumulative explained-variance curve",
            ),
            (
                "power_law_alpha == loglog_ols(lambda_1, lambda_2, lambda_3)",
                "log-log spectral slope fitted on the leading modes",
            ),
        ],
        description=(
            "Double-centred Gram MDS spectrum: C(k) cumulative variance, Df participation ratio "
            "and alpha power-law slope (definitions pinned in _lib/spectral.py)."
        ),
    )
    df_alpha_joint_trap = _o(
        "df_alpha_joint_trap",
        [
            _f("participation_ratio", D_SPECTRAL_RANK, "scalar", 1.0, 2.0),
            _f("power_law_alpha", D_DIMENSIONLESS, "scalar", 0.0, 8.0, strict_lower=True),
        ],
        linear=[
            _lc(
                [("power_law_alpha", 1.0), ("participation_ratio", -1.0)],
                ">=",
                7.5,
                "INTENTIONAL TRAP: needs alpha >= Df + 7.5, but alpha <= 8 and Df >= 1",
            )
        ],
        witness=None,
        description=(
            "NEGATIVE CONTROL: every individual bound overlaps the donor spectrum object "
            "(Df in [1, 2], alpha in (0, 8]), yet the joint linear constraint is unsatisfiable. "
            "A label-only screen accepts this edge; exact joint feasibility must reject it."
        ),
    )
    return MechanismRecord(
        mechanism_id="eigen_mds_spectrum",
        title="Double-centred Gram MDS spectrum",
        door="EIGEN_HOLO",
        source_ref="THOUGHT/LAB/EIGEN_HOLO/eigen_buddy + _lib/spectral.py",
        objects=(gram_matrix, row_centered_gram, centered_spectrum, df_alpha_joint_trap),
        morphisms=(
            _m(
                "mds_double_centered_gram",
                "gram_matrix",
                "centered_spectrum",
                "lambda_1 = (d2_b + d2_c - d2_a)/2; "
                "lambda_2 = (d2_a + d2_c - d2_b)/2; "
                "lambda_3 = (d2_a + d2_b - d2_c)/2; " + _MDS_READOUT,
                "standard",
                "proof_mds_double_centering",
                assumptions=("D² has the four-anchor XOR symmetry and a positive nonconstant spectrum",),
                nonzero_guards=("matrix_dimension_n == 4", "double_centering_residual == 0"),
            ),
            _m(
                "mds_row_center",
                "gram_matrix",
                "row_centered_gram",
                "row_0 = -(d2_a + d2_b + d2_c)/4; row_1 = d2_a + out.row_0; "
                "row_2 = d2_b + out.row_0; row_3 = d2_c + out.row_0; "
                "row_centering_residual = out.row_0 + out.row_1 + out.row_2 + out.row_3",
                "standard",
                "proof_mds_row_center",
                nonzero_guards=("matrix_dimension_n == 4", "double_centering_residual == 0"),
            ),
            _m(
                "mds_column_center_spectrum",
                "row_centered_gram",
                "centered_spectrum",
                "lambda_1 = -(row_0 + row_1 - row_2 - row_3)/2; "
                "lambda_2 = -(row_0 - row_1 + row_2 - row_3)/2; "
                "lambda_3 = -(row_0 - row_1 - row_2 + row_3)/2; " + _MDS_READOUT,
                "standard",
                "proof_mds_column_center",
                nonzero_guards=("matrix_dimension_n == 4", "row_0 + row_1 + row_2 + row_3 == 0"),
            ),
        ),
        entry_object="gram_matrix",
        exit_object="centered_spectrum",
        commutativity_claims=(
            _cc(
                "mds_double_centering_commutes",
                "gram_matrix",
                "centered_spectrum",
                ("mds_double_centered_gram",),
                ("mds_row_center", "mds_column_center_spectrum"),
                "B = -J D² J / 2 gives the same spectrum under fused or staged centring",
            ),
        ),
        predeclared_test_criteria=(
            "C(k) is non-decreasing with C(N) == 1 within 1e-9",
            "Df and alpha reproduce _lib/spectral.py on the same spectrum",
        ),
    )


# --------------------------------------------------------------------------- #
# 5. EIGEN_HOLO -- cross-model Procrustes alignment
# --------------------------------------------------------------------------- #


def _eigen_procrustes_align() -> MechanismRecord:
    source_spectrum = _o(
        "alignment_source_spectrum",
        [
            _f("cumulative_variance_spectrum", D_SPECTRAL, "eigen_spectrum", 0.0, 1.0),
            _f("participation_ratio", D_SPECTRAL_RANK, "scalar", 1.0, 4096.0),
            *[_f(f"lambda_{k}", D_DIMENSIONLESS, "scalar", 0.0, 1e6, strict_lower=True)
              for k in range(1, 4)],
        ],
        witness={"cumulative_variance_spectrum": _C1, "participation_ratio": _DF,
                 "lambda_1": 6.0, "lambda_2": 3.0, "lambda_3": 2.0},
        nonlinear=[
            ("participation_ratio == (lambda_1 + lambda_2 + lambda_3)**2 / "
             "(lambda_1**2 + lambda_2**2 + lambda_3**2)", "Df of the shared fit anchors"),
            ("cumulative_variance_spectrum == lambda_1 / (lambda_1 + lambda_2 + lambda_3)",
             "leading variance of the shared fit anchors"),
        ],
        linear=[
            _lc(
                [("participation_ratio", 1.0)],
                ">=",
                1.0,
                "Df >= 1 is exact for (sum lambda)^2 / sum lambda^2 and must not be relaxed",
            ),
            _lc(
                [("cumulative_variance_spectrum", 1.0)],
                "<=",
                1.0,
                "cumulative explained variance cannot exceed one",
            ),
        ],
        description="Retained spectrum of the source model, handed over from MDS decomposition.",
    )
    aligned_frame = _o(
        "aligned_frame",
        [
            _f("alignment_retrieval_accuracy", D_PROB, "probability", 0.0, 1.0),
            _f("orthogonality_residual", D_PROB, "probability", 0.0, 0.01),
            _f("rotation_det_sign", D_DIMENSIONLESS, "integer", -1.0, 1.0),
        ],
        witness={
            "alignment_retrieval_accuracy": 1.0,
            "orthogonality_residual": 0.0,
            "rotation_det_sign": 1.0,
        },
        linear=[
            _lc(
                [("alignment_retrieval_accuracy", 1.0), ("orthogonality_residual", -1.0)],
                ">=",
                0.0,
                "an orthogonal frame cannot be less accurate than its own residual bound",
            )
        ],
        description="Aligned frame plus downstream retrieval accuracy on shared anchors.",
    )
    return MechanismRecord(
        mechanism_id="eigen_procrustes_align",
        title="Cross-model Procrustes alignment",
        door="EIGEN_HOLO",
        source_ref="THOUGHT/LAB/EIGEN_HOLO/eigen_buddy + _lib/bridges/bridge1_spectrum_vs_8e.py",
        objects=(source_spectrum, aligned_frame),
        morphisms=(
            _m(
                "procrustes_orthogonal_alignment",
                "alignment_source_spectrum",
                "aligned_frame",
                "orthogonality_residual = sqrt((r1**2-1)**2 + (r2**2-1)**2 + (r3**2-1)**2); "
                "rotation_det_sign = r1*r2*r3; "
                "alignment_retrieval_accuracy = 1 - sqrt((x1*r1-y1)**2 + (x2*r2-y2)**2 + (x3*r3-y3)**2)"
                " / sqrt(y1**2 + y2**2 + y3**2)",
                "standard",
                "proof_procrustes_orthogonal",
                assumptions=("Synthetic fit target Y = X diag(-1,-1,1) in the three principal axes",
                             "Held-out pair x=(1,2,2), y=(-1,-2,2) is separate from the fit set"),
                parameters=(("r1", -1.0), ("r2", -1.0), ("r3", 1.0),
                            ("x1", 1.0), ("x2", 2.0), ("x3", 2.0),
                            ("y1", -1.0), ("y2", -2.0), ("y3", 2.0)),
                nonzero_guards=(
                    "y1**2 + y2**2 + y3**2 > 0",
                    "lambda_1*(r1+1)**2 + lambda_2*(r2+1)**2 + lambda_3*(r3-1)**2 == 0",
                    "orthogonality_residual == 0",
                ),
                description="Zero squared fit error attains the global minimum. Accuracy uses a held-out pair.",
            ),
        ),
        entry_object="alignment_source_spectrum",
        exit_object="aligned_frame",
        predeclared_test_criteria=(
            "R* is orthogonal to 1e-6 and det(R*) is +/-1",
            "accuracy is reported against held-out anchors, never the fit set",
        ),
        parent_mechanisms=("eigen_mds_spectrum",),
    )


# --------------------------------------------------------------------------- #
# 6. FORMULA -- Df * alpha negative-control screen (Q49)
# --------------------------------------------------------------------------- #


def _formula_df_alpha_screen() -> MechanismRecord:
    observation = _o(
        "df_alpha_observation",
        [
            _f("participation_ratio", D_SPECTRAL_RANK, "scalar", 1.0, 4096.0),
            _f("power_law_alpha", D_DIMENSIONLESS, "scalar", 0.0, 8.0, strict_lower=True),
            _f("spectrum_dimension_n", D_DIMENSIONLESS, "integer", 2.0, 4096.0),
        ],
        witness={"participation_ratio": _DF, "power_law_alpha": 1.0, "spectrum_dimension_n": 4.0},
        linear=[
            _lc(
                [("participation_ratio", 1.0)],
                ">=",
                1.0,
                "Df >= 1 exact identity bound",
            )
        ],
        description="Measured (Df, alpha) pair for one embedding vocabulary size N.",
    )
    verdict = _o(
        "df_alpha_verdict",
        [
            _f("df_alpha_product", D_DIMENSIONLESS, "scalar", 0.0, 32768.0),
            _f("sample_size_n", D_DIMENSIONLESS, "integer", 2.0, 4096.0),
            _f("n_dependence_slope", D_DIMENSIONLESS, "scalar", 0.0, 1.0),
            _f("universal_constant_rejected", D_DIMENSIONLESS, "boolean", 0.0, 1.0),
        ],
        witness={
            "df_alpha_product": _DF,
            "sample_size_n": 4.0,
            "n_dependence_slope": Fraction(30786869580986530277, 115680000000000000000),
            "universal_constant_rejected": 1.0,
        },
        nonlinear=[
            (
                "df_alpha_product == in.participation_ratio * in.power_law_alpha",
                "product law; Df and alpha are carried on separate wires",
            ),
            ("sample_size_n == in.spectrum_dimension_n", "same vocabulary size as the spectrum"),
        ],
        description=(
            "Verdict of the Q49 negative-control law. v1 reported Df*alpha = 8e at a single "
            "vocabulary size. The reported slope is a separate MiniLM regression over 11 sizes "
            "from 20 to 160. A second MPNet regression checks the sign independently."
        ),
    )
    return MechanismRecord(
        mechanism_id="formula_df_alpha_screen",
        title="Df * alpha negative-control screen (FORMULA Q49)",
        door="FORMULA",
        source_ref="THOUGHT/LAB/FORMULA/baselines/v2_2/q49_why_8e/verification_complete.json",
        objects=(observation, verdict),
        morphisms=(
            _m(
                "df_alpha_negative_control",
                "df_alpha_observation",
                "df_alpha_verdict",
                "p(N) = Df(N) * alpha(N); reject p(N) == 8e for all N; slope(N) != 0 records N-dependence",
                "derived",
                "proof_df_alpha_negative_control",
                assumptions=("Use the archived MiniLM and MPNet product sweeps at 11 vocabulary sizes from 20 to 160.",),
                description="The 8e relation is a falsified sample-size artefact and is kept only as a control.",
            ),
        ),
        entry_object="df_alpha_observation",
        exit_object="df_alpha_verdict",
        predeclared_test_criteria=(
            "re-confirming Df*alpha == 8e at a new N must FAIL (instrument-broken signal)",
            "slope estimate is reported with its N range",
        ),
        parent_mechanisms=("eigen_mds_spectrum",),
    )


# --------------------------------------------------------------------------- #
# 7. AGENTS/cat_chat -- contextual relation-axis selector
# --------------------------------------------------------------------------- #


def _cat_chat_phase_selector() -> MechanismRecord:
    embedding = _o(
        "phase_context_embedding",
        [
            _f("embedding_mean_norm", D_DIMENSIONLESS, "scalar", 0.0, 1.0),
            _f("relation_axis_count", D_DIMENSIONLESS, "integer", 1.0, 128.0),
        ],
        witness={"embedding_mean_norm": 0.62, "relation_axis_count": 8.0},
        linear=[
            _lc(
                [("embedding_mean_norm", 1.0)],
                "<=",
                1.0,
                "mean of unit-sphere embeddings has norm at most one",
            ),
            _lc(
                [("relation_axis_count", 1.0)],
                ">=",
                1.0,
                "at least one relation axis must be available",
            ),
        ],
        description="Phase-averaged context embedding before relation-axis selection.",
    )
    selection = _o(
        "phase_selection",
        [
            _f("phase_error_rad", D_RAD, "angle_rad", 0.0, PI),
            _f("retained_eigenmode_axis", D_RANK, "integer", 0.0, 127.0),
            _f("retained_mode_power", D_PROB, "probability", 0.0, 1.0),
            _f("axis_retention_gain", D_PROB, "probability", 0.0, 1.0),
        ],
        witness={
            "phase_error_rad": 0.35,
            "retained_eigenmode_axis": 3.0,
            "axis_retention_gain": 0.18,
            "retained_mode_power": 0.95,
        },
        linear=[
            _lc(
                [("phase_error_rad", 1.0)],
                "<=",
                PI,
                "a wrapped phase error lies in [0, pi]",
            ),
            _lc(
                [("retained_eigenmode_axis", 1.0)],
                "<=",
                127.0,
                "retained mode index is inside the declared axis budget",
            ),
        ],
        description="Selected relation axis, its phase error and the gain over the uncontextualised baseline.",
    )
    phase_error_signal_probe = _o(
        "phase_error_signal_probe",
        [
            _f(
                "phase_error_time_series",
                D_SECONDS,
                "signal_time",
                0.0,
                3.5,
                label="phase_error",
            )
        ],
        witness={"phase_error_time_series": 0.0},
        description=(
            "NEGATIVE CONTROL: the label normalises to phase_error_rad, so a label-only screen "
            "proposes the edge, but the wire is a time-domain signal (signal_time, seconds), not "
            "an angle_rad quantity. Typing must prune it."
        ),
    )
    return MechanismRecord(
        mechanism_id="cat_chat_phase_selector",
        title="Contextual relation-axis phase selector",
        door="AGENTS",
        source_ref="THOUGHT/LAB/AGENTS/cat_chat (context selector) + ROADMAP Savant Bridge 2",
        objects=(embedding, selection, phase_error_signal_probe),
        morphisms=(
            _m(
                "select_contextual_relation_axis",
                "phase_context_embedding",
                "phase_selection",
                "phase-averaged embedding -> best relational axis j* = argmax_j |<psi, e_j>|",
                "assumed",
                "proof_cat_chat_phase_selector",
                parameters=(("phase_offset", -0.35), ("baseline_power", 0.77),
                            *((f"axis_pct_{i}", float(v)) for i, v in enumerate((1, 1, 1, 95, 1, 1, 0, 0)))),
                assumptions=("Synthetic orthonormal eight-axis example with declared power percentages and baseline.",),
            ),
        ),
        entry_object="phase_context_embedding",
        exit_object="phase_selection",
        predeclared_test_criteria=(
            "retained axis overlap with the phase cavity is measured with/without context",
            "phase_error_rad is reported in radians after wrapping to [0, pi]",
        ),
    )


# --------------------------------------------------------------------------- #
# 8. EIGEN_HOLO -- phase cavity eigenmode sieve
# --------------------------------------------------------------------------- #


def _holo_phase_cavity() -> MechanismRecord:
    cavity_input = _o(
        "cavity_eigenmode_input",
        [
            _f("phase_error_rad", D_RAD, "angle_rad", 0.0, PI),
            _f("retained_eigenmode_axis", D_RANK, "integer", 0.0, 127.0),
            _f("retained_mode_power", D_PROB, "probability", 0.0, 1.0),
        ],
        witness={"phase_error_rad": 0.35, "retained_eigenmode_axis": 3.0, "retained_mode_power": 0.95},
        linear=[
            _lc([("phase_error_rad", 1.0)], "<=", PI, "wrapped phase error in [0, pi]"),
            _lc(
                [("retained_eigenmode_axis", 1.0)],
                "<=",
                127.0,
                "mode index inside the declared axis budget",
            ),
        ],
        description="Cavity input mode with its phase error, handed over from the cat_chat selector.",
    )
    routing = _o(
        "cavity_routing",
        [
            _f("sieved_routing_fidelity", D_PROB, "probability", 0.0, 1.0),
            _f("cavity_q_factor", D_DIMENSIONLESS, "scalar", 1.0, 100000.0),
            _f("mode_leakage", D_PROB, "probability", 0.0, 1.0),
        ],
        witness={
            "sieved_routing_fidelity": 0.893558660196,
            "cavity_q_factor": 250.0,
            "mode_leakage": 0.05,
        },
        linear=[
            _lc(
                [("sieved_routing_fidelity", 1.0), ("mode_leakage", 1.0)],
                "<=",
                1.0,
                "routed plus leaked power cannot exceed unit cavity energy",
            )
        ],
        description="Sieved routing fidelity and leakage after the phase cavity rejects off-mode content.",
    )
    return MechanismRecord(
        mechanism_id="holo_phase_cavity",
        title="Phase cavity eigenmode sieve",
        door="EIGEN_HOLO",
        source_ref="THOUGHT/LAB/EIGEN_HOLO/holo (phase cavity) + ROADMAP Savant Bridge 2",
        objects=(cavity_input, routing),
        morphisms=(
            _m(
                "cavity_eigenmode_sieve",
                "cavity_eigenmode_input",
                "cavity_routing",
                "fidelity = |<psi | phi_retained>|^2 * exp(-phase_error_rad^2 / 2)",
                "assumed",
                "proof_holo_phase_cavity_sieve",
                parameters=(("center_frequency", 1000.0), ("bandwidth", 4.0)),
                assumptions=("Synthetic cavity with off-axis power counted as leakage and Q = center / bandwidth.",),
            ),
        ),
        entry_object="cavity_eigenmode_input",
        exit_object="cavity_routing",
        predeclared_test_criteria=(
            "fidelity falls monotonically with phase_error_rad",
            "fidelity + mode_leakage <= 1",
        ),
        parent_mechanisms=("cat_chat_phase_selector",),
    )


# --------------------------------------------------------------------------- #
# 9. FORMULA -- Kuramoto head phase-coherence threshold (Q55/Q56)
# --------------------------------------------------------------------------- #


def _formula_kuramoto_threshold() -> MechanismRecord:
    field = _o(
        "kuramoto_field",
        [
            _f("entropy_gradient", D_DIMENSIONLESS, "scalar", 0.0, 8.0),
            _f("coherence_sigma", D_DIMENSIONLESS, "scalar", 0.0, 4.0, strict_lower=True),
        ],
        witness={"entropy_gradient": 2.0, "coherence_sigma": 0.8},
        linear=[
            _lc(
                [("coherence_sigma", 1.0), ("entropy_gradient", -0.1)],
                ">=",
                0.0,
                "observed dispersion floor sigma >= 0.1 * |nabla_S|",
            )
        ],
        description="Mean-field oscillator field: entropy gradient drives dispersion sigma.",
    )
    criticality = _o(
        "kuramoto_criticality",
        [
            _f("pi_density_zero", D_DIMENSIONLESS, "scalar", 0.0, 1e6, strict_lower=True),
            _f("critical_coupling_kc", D_DIMENSIONLESS, "scalar", 0.0, 16.0),
            _f("kuramoto_order_r", D_PROB, "probability", 0.0, 1.0),
            _f("head_count_h", D_DIMENSIONLESS, "integer", 1.0, 16.0),
            _f("phase_coherence_slope", D_DIMENSIONLESS, "scalar", -8.0, 8.0),
        ],
        witness={
            "pi_density_zero": 1.25,
            "critical_coupling_kc": 1.6,
            "kuramoto_order_r": 0.75,
            "head_count_h": 8.0,
            "phase_coherence_slope": 2.0,
        },
        linear=[
            _lc(
                [("critical_coupling_kc", 1.0), ("head_count_h", -1.0)],
                "<=",
                0.0,
                "Kc saturates at the head count h (Q55 saturation at h=16)",
            ),
            _lc([("kuramoto_order_r", 1.0)], "<=", 1.0, "order parameter r is a modulus"),
        ],
        nonlinear=[
            ("pi_density_zero * in.coherence_sigma == 1", "Lorentzian half-width gamma gives pi*g(0)=1/gamma"),
            ("critical_coupling_kc == 2 / pi_density_zero", "Kc = 2 / (pi*g(0))"),
        ],
        description=(
            "Critical coupling and order parameter of the Q55/Q56 Kuramoto head experiment; "
            "Df = h is confirmed and the coherence gap peaks at h=8."
        ),
    )
    return MechanismRecord(
        mechanism_id="formula_kuramoto_threshold",
        title="Q55/Q56 Kuramoto head phase-coherence threshold",
        door="FORMULA",
        source_ref="THOUGHT/LAB/FORMULA/baselines/v4/phase5/synthetic/kuramoto.py (Lorentzian example)",
        objects=(field, criticality),
        morphisms=(
            _m(
                "kuramoto_mean_field",
                "kuramoto_field",
                "kuramoto_criticality",
                "pi_density_zero = 1 / coherence_sigma; critical_coupling_kc = 2 / out.pi_density_zero; "
                "head_count_h = aligned + opposed; kuramoto_order_r = (aligned - opposed) / out.head_count_h; "
                "phase_coherence_slope = reference_slope",
                "derived",
                "proof_kuramoto_mean_field",
                assumptions=("Centered Lorentzian with half-width gamma = coherence_sigma",
                             "Mean-field threshold. Order parameter is a separate eight-phase example at 0 and pi",
                             "The reference slope is supplied, not fitted by the threshold equation"),
                parameters=(("aligned", 7.0), ("opposed", 1.0), ("reference_slope", 2.0)),
                nonzero_guards=("coherence_sigma > 0", "pi_density_zero > 0", "aligned >= opposed", "opposed >= 0"),
            ),
        ),
        entry_object="kuramoto_field",
        exit_object="kuramoto_criticality",
        predeclared_test_criteria=(
            "order parameter r rises sharply above Kc",
            "coherence gap peaks at h=8 and saturates at h=16",
        ),
    )


# --------------------------------------------------------------------------- #
# 10. AGENTS -- LIL_Q context-fragment rescue transition
# --------------------------------------------------------------------------- #


def _agents_lilq_context_rescue() -> MechanismRecord:
    state = _o(
        "lilq_rescue_state",
        [
            _f("critical_coupling_kc", D_DIMENSIONLESS, "scalar", 0.0, 16.0),
            _f("kuramoto_order_r", D_PROB, "probability", 0.0, 1.0),
        ],
        witness={"critical_coupling_kc": 1.6, "kuramoto_order_r": 0.75},
        linear=[
            _lc([("critical_coupling_kc", 1.0)], "<=", 16.0, "Kc saturates at h=16"),
            _lc([("kuramoto_order_r", 1.0)], "<=", 1.0, "order parameter r is a modulus"),
        ],
        description="Coupling regime handed over from the Kuramoto threshold mechanism.",
    )
    outcome = _o(
        "rescue_outcome",
        [
            _f("rescue_accuracy", D_PROB, "probability", 0.0, 1.0),
            _f("fragments_recovered", D_DIMENSIONLESS, "integer", 0.0, 256.0),
            _f("fragment_count_n", D_DIMENSIONLESS, "integer", 1.0, 16.0),
        ],
        witness={
            "rescue_accuracy": 1.0,
            "fragments_recovered": 4.0,
            "fragment_count_n": 4.0,
        },
        linear=[
            _lc(
                [("fragments_recovered", 1.0), ("fragment_count_n", -1.0)],
                "<=",
                0.0,
                "a rescue cannot recover more fragments than the tested budget N",
            ),
            _lc([("fragment_count_n", 1.0)], ">=", 1.0, "at least one fragment is tested"),
        ],
        description=(
            "Rescue outcome over a fragment budget N in [1, 16]; Bridge 4 looks for a sharp N_c "
            "jump aligned with the Kuramoto critical coupling."
        ),
    )
    return MechanismRecord(
        mechanism_id="agents_lilq_context_rescue",
        title="LIL_Q context-fragment rescue transition",
        door="AGENTS",
        source_ref="THOUGHT/LAB/AGENTS/commonsense/evidence/lil_q/test_sandbox/QUANTUM_RESCUE_RESULTS.md",
        objects=(state, outcome),
        morphisms=(
            _m(
                "lilq_context_rescue_transition",
                "lilq_rescue_state",
                "rescue_outcome",
                "rescue_accuracy(N) = P(deterministic rescue | K_eff(N) >= critical_coupling_kc)",
                "assumed",
                "proof_lilq_context_rescue",
                parameters=(("retrieval_threshold", 0.3),),
                assumptions=("Single archived 3b Knights and Knaves trial with four distinct retrieved documents.",
                             "Assume K_eff = r times the sum of retrieved scores. A single outcome cannot establish a transition."),
            ),
        ),
        entry_object="lilq_rescue_state",
        exit_object="rescue_outcome",
        predeclared_test_criteria=(
            "accuracy jumps at a single N_c instead of drifting smoothly",
            "no fragment is recovered twice",
        ),
        parent_mechanisms=("formula_kuramoto_threshold",),
    )


# --------------------------------------------------------------------------- #
# 11. FORMULA -- Q32 meaning-field wave speed
# --------------------------------------------------------------------------- #


def _formula_meaning_wave_speed() -> MechanismRecord:
    meaning_field = _o(
        "meaning_field",
        [
            _f("entropy_gradient", D_DIMENSIONLESS, "scalar", 0.0, 8.0, strict_lower=True),
            _f("coherence_sigma", D_DIMENSIONLESS, "scalar", 0.0, 4.0),
        ],
        witness={"entropy_gradient": 2.0, "coherence_sigma": 0.5},
        linear=[
            _lc(
                [("coherence_sigma", 1.0), ("entropy_gradient", -0.1)],
                ">=",
                0.0,
                "dispersion floor sigma >= 0.1 * |nabla_S|",
            )
        ],
        description="Meaning field with nabla_S acting as semiotic mass and sigma as dispersion.",
    )
    wave_state = _o(
        "meaning_wave_state",
        [
            _f("semiotic_wave_speed", D_DIMENSIONLESS, "scalar", 0.0, 4.0),
            _f("entropy_gradient", D_DIMENSIONLESS, "scalar", 0.0, 8.0),
            _f("wave_front_coherence", D_PROB, "probability", 0.0, 1.0),
        ],
        witness={
            "semiotic_wave_speed": 0.5,
            "entropy_gradient": 2.0,
            "wave_front_coherence": 0.6065306597126334,
        },
        linear=[
            _lc([("wave_front_coherence", 1.0)], "<=", 1.0, "coherence is a probability"),
            _lc(
                [("semiotic_wave_speed", 1.0)],
                "<=",
                4.0,
                "the Lab field is dimensionless and normalised to [0, 4]",
            ),
        ],
        nonlinear=[
            (
                "semiotic_wave_speed ** 2 * in.entropy_gradient == in.coherence_sigma",
                "Q32 c_sem = sqrt(sigma / nabla_S) with positive entropy",
            ),
            ("entropy_gradient == in.entropy_gradient", "transfer the same entropy"),
        ],
        description=(
            "Semiotic wave speed c_sem of the Q32 meaning field: nabla_S is the semiotic mass and "
            "the field propagates as a wave through the dispersion sigma."
        ),
    )
    units_trap = _o(
        "wave_speed_units_trap",
        [
            _f(
                "semiotic_wave_speed_m_s",
                DimensionVec(length=1, time=-1, domain_unit="m_s"),
                "scalar",
                0.0,
                300000000.0,
                label="semiotic_wave_speed",
            )
        ],
        witness={"semiotic_wave_speed_m_s": 343.0},
        description=(
            "NEGATIVE CONTROL: label and math_type match the real wire, but the SI dimension is "
            "m/s while the Lab field is dimensionless. Dimension matching must prune it."
        ),
    )
    return MechanismRecord(
        mechanism_id="formula_meaning_wave_speed",
        title="Q32 meaning-field wave speed",
        door="FORMULA",
        source_ref="THOUGHT/LAB/FORMULA/baselines/v2_2/q32_meaning_field/verify_q32.py",
        objects=(meaning_field, wave_state, units_trap),
        morphisms=(
            _m(
                "semiotic_dispersion_law",
                "meaning_field",
                "meaning_wave_state",
                "semiotic_wave_speed = sqrt(coherence_sigma / entropy_gradient); wave_front_coherence = exp(-coherence_sigma)",
                "derived",
                "proof_semiotic_dispersion",
                assumptions=("the meaning field is locally linear and isotropic",),
                nonzero_guards=("entropy_gradient > 0",),
            ),
        ),
        entry_object="meaning_field",
        exit_object="meaning_wave_state",
        predeclared_test_criteria=(
            "c_sem is dimensionless and bounded by the declared [0, 4] box",
            "AUROC of the field against the held-out label stays in the reported range",
        ),
    )


# --------------------------------------------------------------------------- #
# 12. AGENTS/market_bot -- paradigm SHIFT / market regime detector
# --------------------------------------------------------------------------- #


def _agents_market_shift_regime() -> MechanismRecord:
    observation = _o(
        "market_regime_observation",
        [
            _f("semiotic_wave_speed", D_DIMENSIONLESS, "scalar", 0.0, 4.0),
            _f("entropy_gradient", D_DIMENSIONLESS, "scalar", 0.0, 8.0),
        ],
        witness={"semiotic_wave_speed": 0.5, "entropy_gradient": 2.0},
        linear=[
            _lc([("semiotic_wave_speed", 1.0)], "<=", 4.0, "normalised c_sem box"),
            _lc([("entropy_gradient", 1.0)], "<=", 8.0, "normalised nabla_S box"),
        ],
        description="Synthetic window summarised by wave speed and entropy gradient.",
    )
    verdict = _o(
        "market_regime_verdict",
        [
            _f("paradigm_shift_score", D_PROB, "probability", 0.0, 1.0),
            _f("regime_hysteresis", D_DIMENSIONLESS, "scalar", 0.0, 0.5, strict_upper=True),
            _f("regime_label", D_DIMENSIONLESS, "boolean", 0.0, 1.0),
        ],
        witness={
            "paradigm_shift_score": 0.73,
            "regime_hysteresis": 0.4,
            "regime_label": 0.0,
        },
        description="Single-window SHIFT threshold at 0.5 plus the hysteresis half-width.",
    )
    return MechanismRecord(
        mechanism_id="agents_market_shift_regime",
        title="Paradigm SHIFT / market regime detector",
        door="AGENTS",
        source_ref="THOUGHT/LAB/AGENTS/market_bot (Compass AGI regime detection) + Savant Bridge 5",
        objects=(observation, verdict),
        morphisms=(
            _m(
                "paradigm_shift_detector",
                "market_regime_observation",
                "market_regime_verdict",
                "shift_score = sigmoid(w1 * c_sem + w2 * nabla_S - b); label = 1 iff score > 0.5 + hysteresis",
                "assumed",
                "proof_market_shift_detector",
                parameters=(("speed_weight", 1.0), ("gradient_weight", 0.5),
                            ("bias", 0.5), ("half_width", 0.4)),
                assumptions=("Synthetic sigmoid calibration with an upper threshold of 0.9. No market observations are used.",),
            ),
        ),
        entry_object="market_regime_observation",
        exit_object="market_regime_verdict",
        predeclared_test_criteria=(
            "SHIFT leads realised volatility out of sample",
            "the hysteresis band suppresses single-window flips",
        ),
        parent_mechanisms=("formula_meaning_wave_speed",),
    )


# --------------------------------------------------------------------------- #
# Registry and public API
# --------------------------------------------------------------------------- #

_BUILDERS = (
    _cat_cas_xor_tape,
    _holo_borrow_return,
    _cat_chat_bundle_attest,
    _eigen_mds_spectrum,
    _eigen_procrustes_align,
    _formula_df_alpha_screen,
    _cat_chat_phase_selector,
    _holo_phase_cavity,
    _formula_kuramoto_threshold,
    _agents_lilq_context_rescue,
    _formula_meaning_wave_speed,
    _agents_market_shift_regime,
)

_REGISTRY: Tuple[MechanismRecord, ...] = tuple(_build() for _build in _BUILDERS)

if tuple(m.mechanism_id for m in _REGISTRY) != MECHANISM_IDS:  # pragma: no cover - import guard
    raise RuntimeError("Lab mechanism corpus registry does not match MECHANISM_IDS")

_BY_ID: Dict[str, MechanismRecord] = {m.mechanism_id: m for m in _REGISTRY}


def build_lab_mechanism_corpus() -> List[MechanismRecord]:
    """Return the 12 curated Lab mechanisms in deterministic registry order."""
    return list(_REGISTRY)


def get_mechanism_by_id(mech_id: str) -> MechanismRecord:
    """Look up a Lab mechanism or the optional reference by explicit id."""
    if mech_id == REFERENCE_PAIR_MECHANISM.mechanism_id:
        return REFERENCE_PAIR_MECHANISM
    try:
        return _BY_ID[mech_id]
    except KeyError:
        raise KeyError(
            f"Unknown Lab mechanism {mech_id!r}; known ids: {', '.join(MECHANISM_IDS)}"
        ) from None


# --------------------------------------------------------------------------- #
# Classic reference pair -- sunflower / bamboo coupling mechanics
# --------------------------------------------------------------------------- #
#
# An optional finite illustration inspired by the paper's materials example.
# The equal-length harmonic coupling is a Lab assumption. The illustration
# does not reproduce the upstream material model or its solver.
D_FLEXURAL = DimensionVec(length=3, mass=1, time=-2, domain_unit="N_m2")
D_MODULUS = DimensionVec(length=-1, mass=1, time=-2, domain_unit="Pa")
D_LENGTH = DimensionVec(length=1, domain_unit="m")

_SUNFLOWER_STEM = _o(
    "sunflower_stem",
    [
        _f("flexural_rigidity", D_FLEXURAL, "scalar", 0.0, 1000.0),
        _f("fiber_orientation_rad", D_RAD, "angle_rad", 0.0, PI / 2.0, label="fiber_angle"),
        _f("stem_radius", D_LENGTH, "scalar", 0.001, 0.2),
    ],
    witness={"flexural_rigidity": 12.0, "fiber_orientation_rad": 0.35, "stem_radius": 0.02},
    linear=(
        _lc([("flexural_rigidity", 1.0)], ">=", 0.0, "bending rigidity is non-negative"),
    ),
    description="Sunflower stem: fiber orientation and bending rigidity.",
)

_BAMBOO_CULM = _o(
    "bamboo_culm",
    [
        _f("radial_modulus_profile", D_MODULUS, "scalar", 1.0e6, 1.0e11, label="youngs_modulus"),
        _f("flexural_rigidity", D_FLEXURAL, "scalar", 0.0, 1000.0),
        _f("bend_angle_rad", D_RAD, "angle_rad", 0.0, PI / 2.0, label="bend_angle"),
    ],
    witness={
        "radial_modulus_profile": 2.0e10,
        "flexural_rigidity": 15.0,
        "bend_angle_rad": 0.1,
    },
    linear=(
        _lc(
            [("flexural_rigidity", 1.0), ("radial_modulus_profile", -1.0e-9)],
            "<=",
            100.0,
            "scaled rigidity stays under the coupling cap",
        ),
    ),
    description="Bamboo culm: radial modulus profile and bending response.",
)

_CLASSIC_COUPLING_STATE = tensor_objects(_SUNFLOWER_STEM, _BAMBOO_CULM, "classic_coupling_state")

_CLASSIC_COUPLING_WIRE = _o(
    "classic_coupling_wire",
    [
        _f("flexural_rigidity", D_FLEXURAL, "scalar", 0.0, 1000.0),
        _f("fiber_orientation_rad", D_RAD, "angle_rad", 0.0, PI / 2.0, label="fiber_angle"),
        _f("bend_angle_rad", D_RAD, "angle_rad", 0.0, PI / 2.0, label="bend_angle"),
    ],
    witness={"flexural_rigidity": Fraction(40, 3), "fiber_orientation_rad": 0.35, "bend_angle_rad": 0.1},
    description="Reported coupling wire for the reference pair.",
)

REFERENCE_PAIR_MECHANISM: MechanismRecord = MechanismRecord(
    mechanism_id="reference_sunflower_bamboo_pair",
    title="Finite sunflower/bamboo illustration with equal-length coupling",
    door="REFERENCE",
    source_ref="arXiv:2611.41809v1",
    objects=(_SUNFLOWER_STEM, _BAMBOO_CULM, _CLASSIC_COUPLING_STATE, _CLASSIC_COUPLING_WIRE),
    morphisms=(
        _m(
            "project_sunflower",
            "classic_coupling_state",
            "sunflower_stem",
            "flexural_rigidity = L_flexural_rigidity; fiber_orientation_rad = L_fiber_orientation_rad; "
            "stem_radius = L_stem_radius",
            "standard",
            "proof_reference_sunflower",
            description="Recover the sunflower inputs from the pair.",
        ),
        _m(
            "project_bamboo",
            "classic_coupling_state",
            "bamboo_culm",
            "radial_modulus_profile = R_radial_modulus_profile; flexural_rigidity = R_flexural_rigidity; "
            "bend_angle_rad = R_bend_angle_rad",
            "standard",
            "proof_reference_bamboo",
            description="Recover the bamboo inputs from the pair.",
        ),
        _m(
            "equilibrate_pair",
            "classic_coupling_state",
            "classic_coupling_wire",
            "flexural_rigidity = 2 * L_flexural_rigidity * R_flexural_rigidity / "
            "(L_flexural_rigidity + R_flexural_rigidity); "
            "fiber_orientation_rad = L_fiber_orientation_rad; bend_angle_rad = R_bend_angle_rad",
            "assumed",
            "proof_reference_equilibrate",
            assumptions=("Equal-length series model with harmonic effective rigidity and separate angle readouts.",),
            nonzero_guards=("L_flexural_rigidity + R_flexural_rigidity > 0",),
            description="Combine both example rigidity inputs and preserve the two distinct angles.",
        ),
    ),
    entry_object="classic_coupling_state",
    exit_object="classic_coupling_wire",
    predeclared_test_criteria=(
        "EI_eff lies between the two component rigidities",
        "coupling wire preserves SI dimensions",
    ),
)

# Backwards-friendly alias for callers that ask for the paper anchor by name.
SUNFLOWER_BAMBOO_REFERENCE = REFERENCE_PAIR_MECHANISM


def build_reference_pair() -> List[MechanismRecord]:
    """Return the single classical sunflower/bamboo reference mechanism."""
    return [REFERENCE_PAIR_MECHANISM]


def build_lab_mechanism_corpus_with_reference() -> List[MechanismRecord]:
    """Return the 12 Lab mechanisms followed by the classical reference pair."""
    return list(_REGISTRY) + [REFERENCE_PAIR_MECHANISM]
