"""Strict declarative JSON loader for FormalGen mechanism records.

This module is the inverse of :meth:`formalgen.schema.MechanismRecord.to_dict`:

    mechanism_from_dict(mech.to_dict()) == mech

holds exactly for every record whose ``to_dict()`` payload is re-fed to
:func:`mechanism_from_dict` (the whole 12-mechanism Lab corpus satisfies this).

Validation is fail-closed.  Unknown keys, missing required fields, duplicate
JSON keys, non-finite numbers, malformed dimension vectors, unsupported
``math_type`` values and invalid provenance tags all raise :class:`ValueError`
instead of being silently repaired.  A mechanism file is therefore either
loaded into an exactly equivalent frozen dataclass or rejected.

Public API::

    mechanism_from_dict(data)                 -> MechanismRecord
    mechanism_from_json(path)                 -> MechanismRecord
    mechanism_to_json(mech)                   -> str
    discover_mechanism_files(root)            -> list[Path]
"""
from __future__ import annotations

import json
import math
import os
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .schema import (
    PROVENANCE_TAGS,
    VALID_MATH_TYPES,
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
    "discover_mechanism_files",
    "mechanism_from_dict",
    "mechanism_from_json",
    "mechanism_to_json",
]

# Directories that never contain live mechanism payloads.
SKIP_DIR_NAMES = frozenset({"_archive", "archive", "_meta", ".lake", "__pycache__", ".git"})

_MECHANISM_REQUIRED = (
    "mechanism_id",
    "title",
    "door",
    "source_ref",
    "entry_object",
    "exit_object",
    "objects",
    "morphisms",
)
_MECHANISM_OPTIONAL = (
    "commutativity_claims",
    "predeclared_test_criteria",
    "parent_mechanisms",
    "mutation_operator",
    "verification_tier",
)

_DIMENSION_KEYS = (
    "length",
    "mass",
    "time",
    "current",
    "temperature",
    "amount",
    "luminosity",
    "domain_unit",
)

_FIELD_REQUIRED = ("name", "label", "dim", "math_type")
_FIELD_OPTIONAL = ("lower", "upper", "strict_lower", "strict_upper", "required")

_OBJECT_REQUIRED = ("object_id", "fields")
_OBJECT_OPTIONAL = (
    "description",
    "linear_constraints",
    "nonlinear_constraints",
    "witness",
)

_LINEAR_REQUIRED = ("coeffs", "sense", "rhs")
_LINEAR_OPTIONAL = ("description",)

_NONLINEAR_REQUIRED = ("expr",)
_NONLINEAR_OPTIONAL = ("description",)

_MORPHISM_REQUIRED = (
    "morphism_id",
    "src",
    "dst",
    "law_expr",
    "provenance",
    "domain_proof_id",
)
_MORPHISM_OPTIONAL = (
    "assumptions",
    "parameters",
    "nonzero_guards",
    "description",
    "retained_from",
)

_CLAIM_REQUIRED = ("claim_id", "src", "dst", "path_a", "path_b")
_CLAIM_OPTIONAL = ("description",)


# --------------------------------------------------------------------------- #
# Primitive validators
# --------------------------------------------------------------------------- #


def _child(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _index(path: str, index: int) -> str:
    return f"{path}[{index}]"


def _as_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: expected a JSON object, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{path}: object keys must be strings, got {type(key).__name__}")
    return value


def _as_sequence(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{path}: expected a JSON array, got {type(value).__name__}")
    return value


def _check_keys(
    mapping: Mapping[str, Any],
    path: str,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> None:
    allowed = set(required) | set(optional)
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown field(s) {unknown}")
    missing = [key for key in required if key not in mapping]
    if missing:
        raise ValueError(f"{path}: missing required field(s) {missing}")


def _as_str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}: expected a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{path}: must be a non-empty string")
    return value


def _as_optional_str(value: Any, path: str) -> Optional[str]:
    if value is None:
        return None
    return _as_str(value, path)


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path}: expected a boolean, got {type(value).__name__}")
    return value


def _as_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{path}: expected a finite number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path}: numeric value out of range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{path}: non-finite numeric value {value!r}")
    if Decimal(str(number)) != Decimal(str(value)):
        raise ValueError(f"{path}: numeric value loses precision in the wire format")
    return number


def _as_optional_float(value: Any, path: str) -> Optional[float]:
    if value is None:
        return None
    return _as_float(value, path)


def _as_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{path}: expected an integer, got {type(value).__name__}")
    number = _as_float(value, path)
    if not number.is_integer():
        raise ValueError(f"{path}: expected an integer, got {value!r}")
    return int(number)


def _as_str_sequence(value: Any, path: str) -> Tuple[str, ...]:
    items = _as_sequence(value, path)
    return tuple(
        _as_str(item, _index(path, index)) for index, item in enumerate(items)
    )


def _as_pair_sequence(value: Any, path: str) -> Tuple[Tuple[str, float], ...]:
    items = _as_sequence(value, path)
    pairs: List[Tuple[str, float]] = []
    for index, item in enumerate(items):
        item_path = _index(path, index)
        pair = _as_sequence(item, item_path)
        if len(pair) != 2:
            raise ValueError(f"{item_path}: expected a 2-element [name, value] pair")
        name = _as_str(pair[0], _child(item_path, "name"))
        number = _as_float(pair[1], _child(item_path, "value"))
        pairs.append((name, number))
    return tuple(pairs)


# --------------------------------------------------------------------------- #
# Record parsers
# --------------------------------------------------------------------------- #


def _parse_dimension(value: Any, path: str) -> DimensionVec:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_DIMENSION_KEYS)
    exponents = {
        key: _as_int(mapping[key], _child(path, key))
        for key in _DIMENSION_KEYS
        if key != "domain_unit"
    }
    domain_unit = _as_str(mapping["domain_unit"], _child(path, "domain_unit"))
    return DimensionVec(domain_unit=domain_unit, **exponents)


def _parse_field(value: Any, path: str) -> FieldSpec:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_FIELD_REQUIRED, optional=_FIELD_OPTIONAL)
    math_type = _as_str(mapping["math_type"], _child(path, "math_type"))
    if math_type not in VALID_MATH_TYPES:
        raise ValueError(
            f"{_child(path, 'math_type')}: unsupported math_type {math_type!r}; "
            f"expected one of {VALID_MATH_TYPES}"
        )
    return FieldSpec(
        name=_as_str(mapping["name"], _child(path, "name")),
        label=_as_str(mapping["label"], _child(path, "label")),
        dim=_parse_dimension(mapping["dim"], _child(path, "dim")),
        math_type=math_type,
        lower=_as_optional_float(mapping.get("lower"), _child(path, "lower")),
        upper=_as_optional_float(mapping.get("upper"), _child(path, "upper")),
        strict_lower=_as_bool(mapping.get("strict_lower", False), _child(path, "strict_lower")),
        strict_upper=_as_bool(mapping.get("strict_upper", False), _child(path, "strict_upper")),
        required=_as_bool(mapping.get("required", True), _child(path, "required")),
    )


def _parse_linear_constraint(value: Any, path: str) -> LinearConstraint:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_LINEAR_REQUIRED, optional=_LINEAR_OPTIONAL)
    return LinearConstraint(
        coeffs=_as_pair_sequence(mapping["coeffs"], _child(path, "coeffs")),
        sense=_as_str(mapping["sense"], _child(path, "sense")),
        rhs=_as_float(mapping["rhs"], _child(path, "rhs")),
        description=_as_str(
            mapping.get("description", ""), _child(path, "description"), allow_empty=True
        ),
    )


def _parse_nonlinear_constraint(value: Any, path: str) -> NonlinearConstraint:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_NONLINEAR_REQUIRED, optional=_NONLINEAR_OPTIONAL)
    return NonlinearConstraint(
        expr=_as_str(mapping["expr"], _child(path, "expr")),
        description=_as_str(
            mapping.get("description", ""), _child(path, "description"), allow_empty=True
        ),
    )


def _parse_object(value: Any, path: str) -> ObjectSpec:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_OBJECT_REQUIRED, optional=_OBJECT_OPTIONAL)

    object_id = _as_str(mapping["object_id"], _child(path, "object_id"))
    raw_fields = _as_sequence(mapping["fields"], _child(path, "fields"))
    if not raw_fields:
        raise ValueError(f"{_child(path, 'fields')}: an object needs at least one typed field")
    fields = tuple(
        _parse_field(item, _index(_child(path, "fields"), index))
        for index, item in enumerate(raw_fields)
    )
    field_names = [field.name for field in fields]
    duplicates = sorted({name for name in field_names if field_names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{_child(path, 'fields')}: duplicate field name(s) {duplicates}")

    linear = tuple(
        _parse_linear_constraint(item, _index(_child(path, "linear_constraints"), index))
        for index, item in enumerate(
            _as_sequence(mapping.get("linear_constraints", ()), _child(path, "linear_constraints"))
        )
    )
    nonlinear = tuple(
        _parse_nonlinear_constraint(item, _index(_child(path, "nonlinear_constraints"), index))
        for index, item in enumerate(
            _as_sequence(
                mapping.get("nonlinear_constraints", ()),
                _child(path, "nonlinear_constraints"),
            )
        )
    )

    for c in linear:
        unknown = {name for name, _ in c.coeffs} - set(field_names)
        if unknown:
            raise ValueError(f"{path}: unknown constraint fields {sorted(unknown)}")
    witness = _parse_witness(mapping.get("witness"), _child(path, "witness"), field_names)

    return ObjectSpec(
        object_id=object_id,
        fields=fields,
        linear_constraints=linear,
        nonlinear_constraints=nonlinear,
        witness=witness,
        description=_as_str(
            mapping.get("description", ""), _child(path, "description"), allow_empty=True
        ),
    )


def _parse_witness(
    value: Any, path: str, field_names: Sequence[str]
) -> Optional[Tuple[Tuple[str, float | Fraction], ...]]:
    if value is None:
        return None
    mapping = _as_mapping(value, path)
    expected = set(field_names)
    missing = [name for name in field_names if name not in mapping]
    extra = sorted(set(mapping) - expected)
    if missing or extra:
        raise ValueError(
            f"{path}: witness does not match the object fields (missing={missing}, extra={extra})"
        )
    # Re-materialise in declared field order so the frozen tuple compares equal
    # to a corpus-built witness regardless of the JSON key order.
    def coordinate(name):
        value = mapping[name]
        if isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,100}/[1-9][0-9]{0,99}", value):
            return Fraction(value)
        return _as_float(value, _child(path, name))

    return tuple((name, coordinate(name)) for name in field_names)


def _parse_morphism(value: Any, path: str) -> MorphismSpec:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_MORPHISM_REQUIRED, optional=_MORPHISM_OPTIONAL)

    morphism_id = _as_str(mapping["morphism_id"], _child(path, "morphism_id"))
    provenance = _as_str(mapping["provenance"], _child(path, "provenance"))
    if provenance not in PROVENANCE_TAGS:
        raise ValueError(
            f"{_child(path, 'provenance')}: invalid provenance {provenance!r} on "
            f"{morphism_id!r}; expected one of {PROVENANCE_TAGS}"
        )

    return MorphismSpec(
        morphism_id=morphism_id,
        src=_as_str(mapping["src"], _child(path, "src")),
        dst=_as_str(mapping["dst"], _child(path, "dst")),
        law_expr=_as_str(mapping["law_expr"], _child(path, "law_expr")),
        provenance=provenance,
        domain_proof_id=_as_str(mapping["domain_proof_id"], _child(path, "domain_proof_id")),
        assumptions=_as_str_sequence(
            mapping.get("assumptions", ()), _child(path, "assumptions")
        ),
        parameters=_as_pair_sequence(mapping.get("parameters", ()), _child(path, "parameters")),
        nonzero_guards=_as_str_sequence(
            mapping.get("nonzero_guards", ()), _child(path, "nonzero_guards")
        ),
        description=_as_str(
            mapping.get("description", ""), _child(path, "description"), allow_empty=True
        ),
        retained_from=_as_optional_str(
            mapping.get("retained_from"), _child(path, "retained_from")
        ),
    )


def _parse_claim(value: Any, path: str) -> CommutativityClaim:
    mapping = _as_mapping(value, path)
    _check_keys(mapping, path, required=_CLAIM_REQUIRED, optional=_CLAIM_OPTIONAL)

    path_a = _as_str_sequence(mapping["path_a"], _child(path, "path_a"))
    path_b = _as_str_sequence(mapping["path_b"], _child(path, "path_b"))
    if not path_a or not path_b:
        raise ValueError(f"{path}: commutativity paths must contain at least one morphism id")

    return CommutativityClaim(
        claim_id=_as_str(mapping["claim_id"], _child(path, "claim_id")),
        src=_as_str(mapping["src"], _child(path, "src")),
        dst=_as_str(mapping["dst"], _child(path, "dst")),
        path_a=path_a,
        path_b=path_b,
        description=_as_str(
            mapping.get("description", ""), _child(path, "description"), allow_empty=True
        ),
    )


def _unique_or_raise(names: Iterable[str], path: str, label: str) -> None:
    seen: set[str] = set()
    duplicates: List[str] = []
    for name in names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(f"{path}: duplicate {label} id(s) {duplicates}")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def mechanism_from_dict(data: Mapping[str, Any]) -> MechanismRecord:
    """Build a :class:`MechanismRecord` from its canonical ``to_dict()`` payload.

    Raises :class:`ValueError` on any schema deviation; nothing is defaulted
    silently beyond the optional dataclass fields that ``to_dict()`` always
    emits anyway.
    """
    mapping = _as_mapping(data, "mechanism")
    _check_keys(
        mapping,
        "mechanism",
        required=_MECHANISM_REQUIRED,
        optional=_MECHANISM_OPTIONAL,
    )

    raw_objects = _as_sequence(mapping["objects"], "mechanism.objects")
    if not raw_objects:
        raise ValueError("mechanism.objects: a mechanism needs at least one object")
    objects = tuple(
        _parse_object(item, _index("mechanism.objects", index))
        for index, item in enumerate(raw_objects)
    )
    _unique_or_raise((obj.object_id for obj in objects), "mechanism.objects", "object")

    morphisms = tuple(
        _parse_morphism(item, _index("mechanism.morphisms", index))
        for index, item in enumerate(_as_sequence(mapping["morphisms"], "mechanism.morphisms"))
    )
    _unique_or_raise((m.morphism_id for m in morphisms), "mechanism.morphisms", "morphism")

    claims = tuple(
        _parse_claim(item, _index("mechanism.commutativity_claims", index))
        for index, item in enumerate(
            _as_sequence(mapping.get("commutativity_claims", ()), "mechanism.commutativity_claims")
        )
    )
    _unique_or_raise((c.claim_id for c in claims), "mechanism.commutativity_claims", "claim")

    return MechanismRecord(
        mechanism_id=_as_str(mapping["mechanism_id"], "mechanism.mechanism_id"),
        title=_as_str(mapping["title"], "mechanism.title"),
        door=_as_str(mapping["door"], "mechanism.door"),
        source_ref=_as_str(mapping["source_ref"], "mechanism.source_ref"),
        objects=objects,
        morphisms=morphisms,
        entry_object=_as_str(mapping["entry_object"], "mechanism.entry_object"),
        exit_object=_as_str(mapping["exit_object"], "mechanism.exit_object"),
        commutativity_claims=claims,
        predeclared_test_criteria=_as_str_sequence(
            mapping.get("predeclared_test_criteria", ()),
            "mechanism.predeclared_test_criteria",
        ),
        parent_mechanisms=_as_str_sequence(
            mapping.get("parent_mechanisms", ()), "mechanism.parent_mechanisms"
        ),
        mutation_operator=_as_optional_str(
            mapping.get("mutation_operator"), "mechanism.mutation_operator"
        ),
        verification_tier=(
            _as_str(mapping["verification_tier"], "mechanism.verification_tier")
            if "verification_tier" in mapping and mapping["verification_tier"] is not None
            else "verified"
        ),
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} is not permitted")


def _reject_duplicate_json_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def mechanism_from_json(path: Path) -> MechanismRecord:
    """Load and strictly validate one ``*.mechanism.json`` file."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{source}: cannot read mechanism file: {exc}") from exc
    return mechanism_from_text(text, source)


def mechanism_from_text(text: str, source: Path) -> MechanismRecord:
    """Use identical parsing for the working file and staged Git content."""
    try:
        data = json.loads(
            text,
            parse_float=Decimal,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except ValueError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc
    try:
        return mechanism_from_dict(data)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc


def mechanism_to_json(mech: MechanismRecord) -> str:
    """Pretty canonical JSON for a mechanism record (exact ``to_dict()`` payload)."""
    return json.dumps(mech.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def discover_mechanism_files(root: Path) -> List[Path]:
    """Recursively list ``*.mechanism.json`` under ``root`` in deterministic order.

    ``_archive``, ``archive``, ``.lake`` and ``__pycache__`` directories are
    pruned entirely so retired payloads and build caches never re-enter the
    corpus.
    """
    base = Path(root)
    if not base.is_dir():
        raise ValueError(f"{base}: mechanism discovery root is not a directory")

    found: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIR_NAMES)
        for filename in sorted(filenames):
            if filename.endswith(".mechanism.json"):
                found.append(Path(dirpath) / filename)

    return sorted(found, key=lambda item: item.relative_to(base).as_posix())
