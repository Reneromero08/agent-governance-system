"""Proof and observation bindings for the fixed-domain Compass experiments.

Each endpoint in the pinned pairs is an integer or Boolean singleton. Use the
experiment's sealed, exact numerical observations for its graph at that point.
Check the original named theorem separately as a conjunct in the same kernel
judgment. A theorem about a procedure alone cannot determine its measured data.
"""
from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
from typing import Callable, Optional

from .schema import MechanismRecord, MorphismSpec, ObjectSpec
from .typing_and_feasibility import rational

_ROOT = Path(__file__).resolve().parents[2] / "CAT_CAS/active/birth_of_a_compass"
_PINS = json.loads(Path(__file__).with_name("compass_pins.json").read_text(encoding="utf-8"))


def _model_index(pins):
    return {mid: (source, group["lean_sha256"], pin)
            for source, group in pins.items() for mid, pin in group["models"].items()}


_INDEX = _model_index(_PINS)
_INPUTS = ContextVar("formalgen_compass_inputs", default=(None, _INDEX))
_NS_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)")
_SEC_RE = re.compile(r"^\s*section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b")
_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\s*$")
_PRINT_RE = re.compile(r"^#print axioms (\S+)")


@contextmanager
def use_index_reader(reader: Optional[Callable[[Path], bytes]], *, pins=None):
    """Resolve both the pin manifest and its artifacts in the same staged snapshot."""
    token = _INPUTS.set((reader, _INDEX if pins is None else _model_index(pins)))
    try:
        yield
    finally:
        _INPUTS.reset(token)


def _printed_axioms_qualified(lean: str) -> list[str]:
    """Resolve #print axioms names against open Lean namespaces."""
    scopes: list[tuple[str, list[str]]] = []
    found: list[str] = []
    for line in lean.splitlines():
        m_ns = _NS_RE.match(line)
        if m_ns:
            scopes.append(("namespace", m_ns.group(1).split(".")))
            continue
        m_sec = _SEC_RE.match(line)
        if m_sec:
            name = m_sec.group(1)
            scopes.append(("section", name.split(".") if name else []))
            continue
        m_end = _END_RE.match(line)
        if m_end:
            target = m_end.group(1).split(".") if m_end.group(1) else None
            if target is None:
                if scopes:
                    scopes.pop()
            else:
                rem = list(target)
                while rem and scopes:
                    kind, parts = scopes[-1]
                    if not parts:
                        scopes.pop()
                        continue
                    if len(rem) >= len(parts) and rem[-len(parts):] == parts:
                        rem = rem[:-len(parts)]
                        scopes.pop()
                    elif parts[-len(rem):] == rem:
                        scopes[-1] = (kind, parts[:-len(rem)])
                        rem = []
                    else:
                        break
            continue
        m_pr = _PRINT_RE.match(line)
        if m_pr:
            raw = m_pr.group(1)
            prefix = [p for kind, parts in scopes if kind == "namespace" for p in parts]
            if prefix and "." not in raw:
                found.append(".".join(prefix + [raw]))
            else:
                found.append(raw)
    return found


@dataclass(frozen=True)
class Observation:
    source: str
    source_hash: str
    evidence_hash: str
    theorem: str
    point: dict[str, Fraction]
    budget_counts: tuple[int, int, int] | None


def _pinned(path: Path, digest: str) -> bytes:
    reader, _ = _INPUTS.get()
    try:
        if path.resolve() != path or not path.is_relative_to(_ROOT):
            raise ValueError(f"Unexpected Compass path: {path.name}")
        data = reader(path) if reader is not None else path.read_bytes()
    except (OSError, FileNotFoundError) as exc:
        raise ValueError(f"Missing Compass artifact: {path.name}") from exc
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed Compass artifact: {path.name}")
    return data


def _case47(src: dict[str, Fraction], metrics: dict[str, Fraction]) -> dict[str, Fraction]:
    """Enumerate the signed permutations in the original lexicographic order."""
    maps = [tuple(a*b for a, b in zip(p, signs))
            for p in permutations(range(1, 5)) for signs in product((1, -1), repeat=4)]

    def apply(route, state):
        return tuple(state[abs(i)-1] * (1 if i > 0 else -1) for i in route)

    state = src["compass_state"]
    if "route_one" in src:
        panel = [(maps[int(src[f"route_{key}"])], maps[int(src[f"reply_{key}"])])
                 for key in ("one", "four")]
        surviving = [i for i, m in enumerate(maps)
                     if all(apply(a, m) == apply(m, b) for a, b in panel)]
        if len(surviving) != metrics["surviving_maps"] or len(surviving) != 2:
            raise ValueError("Wrong Compass survivor count")
        return {"compass_map_lo": Fraction(surviving[0]), "compass_map_hi": Fraction(surviving[1]),
                "compass_state": state}
    x = list(product((1, -1), repeat=4))[int(state)]
    images = [apply(maps[int(src[key])], x) for key in ("compass_map_lo", "compass_map_hi")]
    votes = sum(v[0] == v[3] for v in images)
    if votes != metrics["be_agreement_votes"]:
        raise ValueError("Wrong Compass vote count")
    return {"compass_be_same": Fraction(votes == len(images)),
            "compass_a_b_settled": Fraction(len({v[0] for v in images}) == 1)}


def observation(record: MechanismRecord, law: MorphismSpec, src: dict[str, Fraction],
                target: ObjectSpec) -> Observation | None:
    _, index = _INPUTS.get()
    entry = index.get(record.mechanism_id)
    if not entry:
        return None
    relative, digest, pin = entry
    if record.sha256() != pin["record_sha256"]:
        return None
    if record.morphisms != (law,) or record.object_map()[record.exit_object] != target:
        raise ValueError("Compass law or endpoint differs from the pinned experiment")
    origin = record.object_map()[record.entry_object]
    for obj in (origin, target):
        if any(f.lower is None or f.lower != f.upper or f.math_type not in {"integer", "boolean"}
               for f in obj.fields):
            raise ValueError("Compass observations require fixed discrete domains")
    if src != {f.name: rational(f.lower) for f in origin.fields}:
        raise ValueError("Compass observation requested at a different input")
    # All paths and executable bytes come from the trusted local pin set.
    path = _ROOT / relative
    # The manifest locates the file. Issued records bind the pre-migration
    # study identifier in their hash, independently of its storage location.
    source = relative.split("/", 2)[2] if relative.startswith("studies/") else relative
    if record.source_ref != f"THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/{source}":
        raise ValueError("Wrong Compass proof file")
    lean = _pinned(path, digest).decode("utf-8")
    evidence = json.loads(_pinned(path.with_name(pin["evidence"]), pin["evidence_sha256"]))
    # The coordinate studies also commit to the original controller, proposals,
    # measurements and .holo packets. Only a pinned envelope can name files.
    if "compass_files_sha256" in evidence:
        files = evidence["compass_files_sha256"]
        if not files or evidence.get("inputs") != src:
            raise ValueError("Missing Compass files or incorrect transfer input")
        for name, expected in files.items():
            _pinned(_ROOT / name, expected)
    cert = evidence["formalgen_certification"]
    if (cert["mechanism_id"] != record.mechanism_id or cert["record_sha256"] != pin["record_sha256"]
            or cert["accepted"] is not True
            or cert["lean_status"] != "lean_kernel_verified"):
        raise ValueError("Unbound Compass evidence")
    theorem = law.domain_proof_id
    names = _printed_axioms_qualified(lean)
    if (names.count(theorem) != 1 or not re.fullmatch(r"[A-Za-z][\w.]*", theorem)
            or not re.fullmatch(r"[a-z][a-z0-9_]*", record.mechanism_id)):
        raise ValueError("Missing or ambiguous Compass theorem")
    tests = cert["numerical_results"]
    metrics = {t["test_id"]: rational(t["actual"]) for t in tests
               if t["passed"] and t["rel_tol"] == 0 and t["actual"] == t["predicted"]}
    if len(metrics) != len(tests):
        raise ValueError("Expected distinct exact Compass measurements")
    mid = record.mechanism_id
    counts = None
    if mid in {"compass_restrict", "compass_certify"}:
        point = _case47(src, metrics)
    else:
        point = {f.name: metrics[f.name] for f in target.fields}
        if "metrics" in evidence and any(rational(evidence["metrics"][k]) != v for k, v in point.items()):
            raise ValueError("Compass payload and sealed measurements disagree")
        if mid in {"map_blend", "trust_history"}:
            # The two original protocols score nine and six methods per face.
            methods = 9 if mid == "map_blend" else 6
            paid, forecasts = metrics["purchases"], metrics["forecasts"]
            if (metrics["sites"] != src["sites"] or min(paid, forecasts) <= 0
                    or paid.denominator != 1 or forecasts.denominator != 1
                    or paid * methods != point["budget"] * forecasts):
                raise ValueError("Compass purchase budget disagrees with forecast totals")
            counts = methods, int(paid), int(forecasts)
    if point != {f.name: rational(f.lower) for f in target.fields}:
        raise ValueError("Compass measurement disagrees with the declared endpoint")

    # Keep every proof intact. The point certificate owns the Std import and
    # prints the dependencies of the conjunction that uses this theorem.
    body = "\n".join(line for line in lean.splitlines()
                     if line.strip() != "import Std" and not line.startswith("#print axioms "))
    source = f"section\nset_option autoImplicit true\n{body}\nend"
    return Observation(source, digest, pin["evidence_sha256"], theorem, point, counts)
