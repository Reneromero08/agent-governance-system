"""Core categorical data structures for FormalGen (arXiv:2611.41809v1).

Represents:
  - Interfaces / Objects (X, D_X) with typed fields, SI/domain dimensions,
    bounds, linear constraints, and explicit nonlinear constraints.
  - Laws / Morphisms f: (X, D_X) -> (Y, D_Y) with strict provenance labels
    ("source" | "derived" | "standard" | "assumed") and domain-preservation
    proof references.
  - Commutativity claims g o f = h o k.
  - Mechanism records with deterministic canonical JSON and SHA-256 digests.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROVENANCE_TAGS = ("source", "derived", "standard", "assumed")
VERIFICATION_TIERS = ("verified", "draft")

VALID_MATH_TYPES = (
    "scalar",
    "integer",
    "probability",
    "angle_rad",
    "vector",
    "unit_sphere_vec",
    "matrix",
    "eigen_spectrum",
    "field_spatial",
    "signal_time",
    "state_tape",
    "receipt_hash",
    "boolean",
)


@dataclass(frozen=True)
class DimensionVec:
    """Physical SI base-unit exponents plus Lab computational dimension tag.

    Tuple order: (length_m, mass_kg, time_s, current_A, temp_K, amount_mol, lum_cd).
    ``domain_unit`` distinguishes dimensionless computational quantities
    (e.g. "dimensionless", "bits", "rad", "prob", "rank", "hash256", "spectral_index").
    """

    length: int = 0
    mass: int = 0
    time: int = 0
    current: int = 0
    temperature: int = 0
    amount: int = 0
    luminosity: int = 0
    domain_unit: str = "dimensionless"

    def as_tuple(self) -> Tuple[int, int, int, int, int, int, int, str]:
        return (
            self.length,
            self.mass,
            self.time,
            self.current,
            self.temperature,
            self.amount,
            self.luminosity,
            self.domain_unit,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DIM_DIMENSIONLESS = DimensionVec(domain_unit="dimensionless")
DIM_BITS = DimensionVec(domain_unit="bits")
DIM_RAD = DimensionVec(domain_unit="rad")
DIM_PROB = DimensionVec(domain_unit="prob")
DIM_RANK = DimensionVec(domain_unit="rank")
DIM_HASH256 = DimensionVec(domain_unit="hash256")
DIM_SPECTRAL = DimensionVec(domain_unit="spectral_ratio")
DIM_FLEXURAL_RIGIDITY = DimensionVec(length=3, mass=1, time=-2, domain_unit="N_m2")
DIM_MODULUS = DimensionVec(length=-1, mass=1, time=-2, domain_unit="Pa")
DIM_LENGTH = DimensionVec(length=1, domain_unit="m")


@dataclass(frozen=True)
class FieldSpec:
    """Typed quantity carried on a categorical wire (interface object)."""

    name: str
    label: str
    dim: DimensionVec
    math_type: str
    lower: Optional[float] = None
    upper: Optional[float] = None
    strict_lower: bool = False
    strict_upper: bool = False
    required: bool = True

    def __post_init__(self) -> None:
        if self.math_type not in VALID_MATH_TYPES:
            raise ValueError(f"Unsupported math_type {self.math_type!r}; expected one of {VALID_MATH_TYPES}")
        if self.lower is not None and not math.isfinite(self.lower):
            raise ValueError(f"Non-finite lower bound on field {self.name!r}")
        if self.upper is not None and not math.isfinite(self.upper):
            raise ValueError(f"Non-finite upper bound on field {self.name!r}")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(f"Invalid bounds [{self.lower}, {self.upper}] on field {self.name!r}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dim"] = self.dim.to_dict()
        return d


@dataclass(frozen=True)
class LinearConstraint:
    """Joint linear inequality/equality over object fields: sum(coeffs[f] * x_f) (<= | >= | ==) rhs."""

    coeffs: Tuple[Tuple[str, float], ...]
    sense: str  # "<=", ">=", "=="
    rhs: float
    description: str = ""

    def __post_init__(self) -> None:
        if self.sense not in ("<=", ">=", "=="):
            raise ValueError(f"Invalid constraint sense {self.sense!r}")
        if not math.isfinite(self.rhs):
            raise ValueError("LinearConstraint rhs must be finite")
        for fname, c in self.coeffs:
            if not fname or not math.isfinite(c):
                raise ValueError(f"Invalid linear coefficient ({fname!r}, {c!r})")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coeffs": [[k, v] for k, v in self.coeffs],
            "sense": self.sense,
            "rhs": self.rhs,
            "description": self.description,
        }


@dataclass(frozen=True)
class NonlinearConstraint:
    """Explicitly recorded nonlinear condition (omitted from linear screen, checked later)."""

    expr: str
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObjectSpec:
    """Categorical object (X, D_X): typed fields + admissible domain D_X + witness state."""

    object_id: str
    fields: Tuple[FieldSpec, ...]
    linear_constraints: Tuple[LinearConstraint, ...] = ()
    nonlinear_constraints: Tuple[NonlinearConstraint, ...] = ()
    witness: Optional[Tuple[Tuple[str, float | Fraction], ...]] = None
    description: str = ""

    def field_map(self) -> Dict[str, FieldSpec]:
        return {f.name: f for f in self.fields}

    def has_recorded_domain(self) -> bool:
        return any(f.lower is not None or f.upper is not None for f in self.fields) or bool(
            self.linear_constraints
        )

    def witness_dict(self) -> Optional[Dict[str, float | Fraction]]:
        if self.witness is None:
            return None
        return dict(self.witness)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "description": self.description,
            "fields": [f.to_dict() for f in self.fields],
            "linear_constraints": [c.to_dict() for c in self.linear_constraints],
            "nonlinear_constraints": [c.to_dict() for c in self.nonlinear_constraints],
            "witness": {k: f"{v.numerator}/{v.denominator}" if isinstance(v, Fraction) else v
                        for k, v in self.witness} if self.witness is not None else None,
        }


@dataclass(frozen=True)
class MorphismSpec:
    """Categorical morphism (law) f: (X, D_X) -> (Y, D_Y)."""

    morphism_id: str
    src: str
    dst: str
    law_expr: str
    provenance: str  # "source" | "derived" | "standard" | "assumed"
    domain_proof_id: str
    assumptions: Tuple[str, ...] = ()
    parameters: Tuple[Tuple[str, float], ...] = ()
    nonzero_guards: Tuple[str, ...] = ()
    description: str = ""
    retained_from: Optional[str] = None

    def __post_init__(self) -> None:
        if self.provenance not in PROVENANCE_TAGS:
            raise ValueError(
                f"Invalid provenance {self.provenance!r} on {self.morphism_id!r}; expected {PROVENANCE_TAGS}"
            )
        if not self.src or not self.dst:
            raise ValueError(f"Morphism {self.morphism_id!r} must specify both src and dst")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "morphism_id": self.morphism_id,
            "src": self.src,
            "dst": self.dst,
            "law_expr": self.law_expr,
            "provenance": self.provenance,
            "domain_proof_id": self.domain_proof_id,
            "assumptions": list(self.assumptions),
            "parameters": [[k, v] for k, v in self.parameters],
            "nonzero_guards": list(self.nonzero_guards),
            "description": self.description,
            "retained_from": self.retained_from,
        }


@dataclass(frozen=True)
class CommutativityClaim:
    """Equality claim between two paths sharing source and target: path_a == path_b."""

    claim_id: str
    src: str
    dst: str
    path_a: Tuple[str, ...]
    path_b: Tuple[str, ...]
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "src": self.src,
            "dst": self.dst,
            "path_a": list(self.path_a),
            "path_b": list(self.path_b),
            "description": self.description,
        }


@dataclass(frozen=True)
class MechanismRecord:
    """Verified or candidate mechanism record in the FormalGen registry."""

    mechanism_id: str
    title: str
    door: str  # e.g. "CAT_CAS", "EIGEN_HOLO", "FORMULA", "AGENTS", "MUTATION"
    source_ref: str
    objects: Tuple[ObjectSpec, ...]
    morphisms: Tuple[MorphismSpec, ...]
    entry_object: str
    exit_object: str
    commutativity_claims: Tuple[CommutativityClaim, ...] = ()
    predeclared_test_criteria: Tuple[str, ...] = ()
    parent_mechanisms: Tuple[str, ...] = ()
    mutation_operator: Optional[str] = None
    verification_tier: str = "verified"

    def __post_init__(self) -> None:
        if self.verification_tier not in VERIFICATION_TIERS:
            raise ValueError(
                f"Invalid verification_tier {self.verification_tier!r} on {self.mechanism_id!r}; "
                f"expected one of {VERIFICATION_TIERS}"
            )

    def object_map(self) -> Dict[str, ObjectSpec]:
        return {o.object_id: o for o in self.objects}

    def morphism_map(self) -> Dict[str, MorphismSpec]:
        return {m.morphism_id: m for m in self.morphisms}

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "mechanism_id": self.mechanism_id,
            "title": self.title,
            "door": self.door,
            "source_ref": self.source_ref,
            "entry_object": self.entry_object,
            "exit_object": self.exit_object,
            "objects": [o.to_dict() for o in self.objects],
            "morphisms": [m.to_dict() for m in self.morphisms],
            "commutativity_claims": [c.to_dict() for c in self.commutativity_claims],
            "predeclared_test_criteria": list(self.predeclared_test_criteria),
            "parent_mechanisms": list(self.parent_mechanisms),
            "mutation_operator": self.mutation_operator,
        }
        if self.verification_tier != "verified":
            payload["verification_tier"] = self.verification_tier
        return payload

    def sha256(self) -> str:
        return sha256_record(self.to_dict())


_DRAFT_PINS_PATH = Path(__file__).with_name("draft_pins.json")
_DRAFT_PINS: Dict[str, Dict[str, str]] = (
    json.loads(_DRAFT_PINS_PATH.read_text(encoding="utf-8"))
    if _DRAFT_PINS_PATH.is_file()
    else {}
)


def effective_verification_tier(mech: MechanismRecord) -> str:
    """Return 'draft' for explicit drafts or hash-pinned legacy empirical summaries, else 'verified'."""
    if mech.verification_tier == "draft":
        return "draft"
    pin = _DRAFT_PINS.get(mech.mechanism_id)
    if pin is not None and pin.get("record_sha256") == mech.sha256():
        return "draft"
    return "verified"


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON serialization (strict, no NaN)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_record(obj: Any) -> str:
    """SHA-256 hex digest over canonical JSON of any FormalGen record."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()
