"""FormalGen: Category-theoretic formalization & verification engine for THOUGHT/LAB.

Implements Marom & Buehler (arXiv:2611.41809v1) adapted to AGS/THOUGHT/LAB
mechanisms with canonical thought.catalytic_receipt.v1 custody.
"""
from __future__ import annotations

from .composer import (
    CertifiedChainProof,
    ComposedPath,
    assemble_domain_chain_proof,
    compose_path,
    diagonal_morphism,
    find_internal_path,
    identity_morphism,
    tensor_objects,
    validate_mechanism_diagram,
)
from .compositional_graph import CompositionalGraph, DirectedConnection
from .diagnostics import audit_evidence_file, audit_theory_directory
from .equations import record_obligations
from .lean_certifier import (
    LeanCertificationResult,
    audit_lean_certificate,
    certify_lean_source,
    certify_point,
    extract_locked_skeleton,
    find_lean_binary,
    generate_chain_reuse_lean,
    generate_mechanism_lean,
    verify_repair_preserves_lock,
)
from .mutators import (
    fault_check_mutation,
    mutate_addition,
    mutate_crossover,
    mutate_substitution,
)
from .pipeline import (
    FormalGenPipeline,
    NumericalTestSpec,
    PipelineAcceptanceRecord,
    SourceReviewVerdict,
    certify_mechanism_with_evidence,
    run_numerical_test,
    source_review,
)
from .schema import (
    PROVENANCE_TAGS,
    CommutativityClaim,
    DimensionVec,
    FieldSpec,
    LinearConstraint,
    MechanismRecord,
    MorphismSpec,
    NonlinearConstraint,
    ObjectSpec,
    canonical_json_bytes,
    sha256_record,
)
from .typing_and_feasibility import (
    FeasibilityResult,
    TypingMatchReport,
    canonical_wire_vocabulary,
    check_joint_feasibility,
    field_signature,
    fields_type_compatible,
    match_object_interfaces,
    normalize_label,
)

__all__ = [
    "PROVENANCE_TAGS",
    "CertifiedChainProof",
    "CommutativityClaim",
    "ComposedPath",
    "CompositionalGraph",
    "DimensionVec",
    "DirectedConnection",
    "FeasibilityResult",
    "FieldSpec",
    "FormalGenPipeline",
    "LeanCertificationResult",
    "LinearConstraint",
    "MechanismRecord",
    "MorphismSpec",
    "NonlinearConstraint",
    "NumericalTestSpec",
    "ObjectSpec",
    "PipelineAcceptanceRecord",
    "SourceReviewVerdict",
    "TypingMatchReport",
    "assemble_domain_chain_proof",
    "audit_evidence_file",
    "audit_lean_certificate",
    "audit_theory_directory",
    "canonical_json_bytes",
    "canonical_wire_vocabulary",
    "certify_lean_source",
    "certify_point",
    "certify_mechanism_with_evidence",
    "check_joint_feasibility",
    "compose_path",
    "diagonal_morphism",
    "extract_locked_skeleton",
    "fault_check_mutation",
    "field_signature",
    "fields_type_compatible",
    "find_internal_path",
    "find_lean_binary",
    "generate_chain_reuse_lean",
    "generate_mechanism_lean",
    "identity_morphism",
    "match_object_interfaces",
    "mutate_addition",
    "mutate_crossover",
    "mutate_substitution",
    "normalize_label",
    "record_obligations",
    "run_numerical_test",
    "sha256_record",
    "source_review",
    "tensor_objects",
    "validate_mechanism_diagram",
    "verify_repair_preserves_lock",
]
