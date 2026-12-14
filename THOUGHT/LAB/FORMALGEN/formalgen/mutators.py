"""FormalGen genetic mutation operators over verified mechanism records.

Implements the three mutation operators of FormalGen (arXiv:2611.41809v1):

  addition      -- graft new objects and a new morphism (plus an optional
                   combiner morphism) onto a retained parent diagram;
  substitution  -- replace one morphism with a functional alternative that keeps
                   the exact same input/output boundary (src/dst fixed);
  crossover     -- transfer a connected donor subdiagram into a recipient
                   mechanism, attaching it through an entry map and an exit map.

Every operator preserves full provenance: retained parent morphisms are tagged
with ``retained_from=<parent_id>``, the new record names its parents in
``parent_mechanisms``, and the result must pass ``validate_mechanism_diagram``
before it is returned. ``fault_check_mutation`` is the independent post-hoc
audit used by the pipeline's Test & Verify stage.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .composer import find_internal_path, validate_mechanism_diagram
from .schema import (
    PROVENANCE_TAGS,
    MechanismRecord,
    MorphismSpec,
    ObjectSpec,
)

MUTATION_OPERATORS = ("addition", "substitution", "crossover")


def _retag_retained(morphism: MorphismSpec, parent_id: str) -> MorphismSpec:
    """Tag a retained parent morphism once; never overwrite existing provenance."""
    if morphism.retained_from:
        return morphism
    return replace(morphism, retained_from=parent_id)


def _require_new_mechanism_id(new_mechanism_id: str, parent_ids: Sequence[str]) -> None:
    if not new_mechanism_id or not new_mechanism_id.strip():
        raise ValueError("new_mechanism_id must be a non-empty string")
    if new_mechanism_id in parent_ids:
        raise ValueError(
            f"new_mechanism_id {new_mechanism_id!r} must differ from its parent "
            f"mechanism ids {list(parent_ids)}"
        )


def _default_title(parent: MechanismRecord, operator: str, new_mechanism_id: str) -> str:
    return f"{parent.title} [{operator}:{new_mechanism_id}]"


def _validate_or_raise(mutated: MechanismRecord, operator: str) -> MechanismRecord:
    errors = validate_mechanism_diagram(mutated)
    if errors:
        raise ValueError(
            f"{operator} mutation {mutated.mechanism_id!r} produced an invalid mechanism diagram: {errors}"
        )
    return mutated


def _check_unique_morphism_id(morphism: MorphismSpec, taken: Set[str]) -> None:
    if morphism.morphism_id in taken:
        raise ValueError(f"Duplicate morphism_id {morphism.morphism_id!r} would be introduced")
    taken.add(morphism.morphism_id)


# --------------------------------------------------------------------- addition
def mutate_addition(
    parent: MechanismRecord,
    new_mechanism_id: str,
    added_morphism: MorphismSpec,
    extra_objects: Sequence[ObjectSpec] = (),
    combiner_morphism: Optional[MorphismSpec] = None,
    new_exit_object: Optional[str] = None,
    title: Optional[str] = None,
) -> MechanismRecord:
    """Retain the whole parent diagram and graft new objects + morphisms onto it."""
    _require_new_mechanism_id(new_mechanism_id, (parent.mechanism_id,))

    objects: List[ObjectSpec] = list(parent.objects)
    object_ids: Set[str] = {obj.object_id for obj in objects}
    for obj in extra_objects:
        if obj.object_id in object_ids:
            raise ValueError(f"extra object {obj.object_id!r} collides with an existing object id")
        objects.append(obj)
        object_ids.add(obj.object_id)

    morphisms: List[MorphismSpec] = [_retag_retained(m, parent.mechanism_id) for m in parent.morphisms]
    morphism_ids: Set[str] = {m.morphism_id for m in morphisms}

    _check_unique_morphism_id(added_morphism, morphism_ids)
    morphisms.append(added_morphism)
    if combiner_morphism is not None:
        _check_unique_morphism_id(combiner_morphism, morphism_ids)
        morphisms.append(combiner_morphism)

    exit_object = new_exit_object if new_exit_object is not None else parent.exit_object
    if exit_object not in object_ids:
        raise ValueError(f"exit object {exit_object!r} is not present in the mutated object set")

    mutated = MechanismRecord(
        mechanism_id=new_mechanism_id,
        title=title or _default_title(parent, "addition", new_mechanism_id),
        door=parent.door,
        source_ref=parent.source_ref,
        objects=tuple(objects),
        morphisms=tuple(morphisms),
        entry_object=parent.entry_object,
        exit_object=exit_object,
        commutativity_claims=parent.commutativity_claims,
        predeclared_test_criteria=parent.predeclared_test_criteria,
        parent_mechanisms=(parent.mechanism_id,),
        mutation_operator="addition",
    )

    if new_exit_object is not None and find_internal_path(mutated, mutated.entry_object, exit_object) is None:
        raise ValueError(
            f"addition mutation {new_mechanism_id!r} never reaches new exit object {exit_object!r} "
            f"from entry {mutated.entry_object!r}"
        )
    return _validate_or_raise(mutated, "addition")


# ----------------------------------------------------------------- substitution
def mutate_substitution(
    parent: MechanismRecord,
    new_mechanism_id: str,
    target_morphism_id: str,
    replacement_morphism: MorphismSpec,
    title: Optional[str] = None,
) -> MechanismRecord:
    """Replace one morphism while preserving its exact input/output boundary."""
    _require_new_mechanism_id(new_mechanism_id, (parent.mechanism_id,))

    parent_map = parent.morphism_map()
    if target_morphism_id not in parent_map:
        raise ValueError(f"target morphism {target_morphism_id!r} does not exist in {parent.mechanism_id!r}")
    target = parent_map[target_morphism_id]

    if replacement_morphism.src != target.src or replacement_morphism.dst != target.dst:
        raise ValueError(
            f"substitution violates the fixed boundary: target {target.morphism_id!r} is "
            f"{target.src!r} -> {target.dst!r}, replacement is "
            f"{replacement_morphism.src!r} -> {replacement_morphism.dst!r}"
        )

    other_ids = {m.morphism_id for m in parent.morphisms if m.morphism_id != target_morphism_id}
    if replacement_morphism.morphism_id in other_ids:
        raise ValueError(
            f"replacement morphism_id {replacement_morphism.morphism_id!r} "
            f"collides with a retained morphism"
        )

    morphisms: List[MorphismSpec] = []
    for m in parent.morphisms:
        if m.morphism_id == target_morphism_id:
            morphisms.append(replacement_morphism)
        else:
            morphisms.append(_retag_retained(m, parent.mechanism_id))

    surviving_ids = {m.morphism_id for m in morphisms}
    surviving_claims = tuple(
        claim
        for claim in parent.commutativity_claims
        if all(step in surviving_ids for step in claim.path_a + claim.path_b)
    )

    mutated = MechanismRecord(
        mechanism_id=new_mechanism_id,
        title=title or _default_title(parent, "substitution", new_mechanism_id),
        door=parent.door,
        source_ref=parent.source_ref,
        objects=parent.objects,
        morphisms=tuple(morphisms),
        entry_object=parent.entry_object,
        exit_object=parent.exit_object,
        commutativity_claims=surviving_claims,
        predeclared_test_criteria=parent.predeclared_test_criteria,
        parent_mechanisms=(parent.mechanism_id,),
        mutation_operator="substitution",
    )
    return _validate_or_raise(mutated, "substitution")


# -------------------------------------------------------------------- crossover
def _connected_components(object_ids: Sequence[str], edges: Sequence[Tuple[str, str]]) -> int:
    parent: Dict[str, str] = {oid: oid for oid in object_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(oid) for oid in object_ids})


def mutate_crossover(
    recipient: MechanismRecord,
    donor: MechanismRecord,
    new_mechanism_id: str,
    donor_morphism_ids: Sequence[str],
    entry_map: MorphismSpec,
    exit_map: MorphismSpec,
    replace_morphism_id: Optional[str] = None,
    title: Optional[str] = None,
) -> MechanismRecord:
    """Transfer a connected donor subdiagram into the recipient via typed entry/exit maps.

    Donor object ids are kept verbatim unless they collide with a recipient
    object id, in which case they are namespaced as
    ``<donor_mechanism_id>__<object_id>``. ``entry_map``/``exit_map`` may address
    the donor side by either the original or the final object id; donor-side
    endpoints are resolved through the same rename map.
    """
    _require_new_mechanism_id(new_mechanism_id, (recipient.mechanism_id, donor.mechanism_id))

    donor_morphism_ids = tuple(donor_morphism_ids)
    if not donor_morphism_ids:
        raise ValueError("crossover requires at least one donor morphism id")
    if len(set(donor_morphism_ids)) != len(donor_morphism_ids):
        raise ValueError("crossover donor_morphism_ids must be distinct")

    donor_morphism_map = donor.morphism_map()
    missing = [mid for mid in donor_morphism_ids if mid not in donor_morphism_map]
    if missing:
        raise ValueError(f"donor mechanism {donor.mechanism_id!r} lacks morphisms {missing}")

    transferred = [donor_morphism_map[mid] for mid in donor_morphism_ids]

    # Connected-subdiagram requirement: all touched donor objects in one component.
    touched_objects: List[str] = []
    for m in transferred:
        for oid in (m.src, m.dst):
            if oid not in touched_objects:
                touched_objects.append(oid)
    components = _connected_components(touched_objects, [(m.src, m.dst) for m in transferred])
    if components != 1:
        raise ValueError(
            f"donor morphisms {list(donor_morphism_ids)} do not form a connected subdiagram "
            f"({components} components)"
        )

    donor_object_map = donor.object_map()
    absent = [oid for oid in touched_objects if oid not in donor_object_map]
    if absent:
        raise ValueError(f"donor mechanism {donor.mechanism_id!r} lacks objects {absent}")

    # Preserve recipient diagram (optionally cutting one morphism out).
    recipient_morphisms: List[MorphismSpec] = []
    for m in recipient.morphisms:
        if replace_morphism_id is not None and m.morphism_id == replace_morphism_id:
            continue
        recipient_morphisms.append(_retag_retained(m, recipient.mechanism_id))
    if replace_morphism_id is not None and len(recipient_morphisms) == len(recipient.morphisms):
        raise ValueError(
            f"replace_morphism_id {replace_morphism_id!r} does not exist "
            f"in {recipient.mechanism_id!r}"
        )

    objects: List[ObjectSpec] = list(recipient.objects)
    taken_object_ids: Set[str] = {obj.object_id for obj in objects}
    rename: Dict[str, str] = {}
    for oid in touched_objects:
        final_id = oid
        if final_id in taken_object_ids:
            final_id = f"{donor.mechanism_id}__{oid}"
            while final_id in taken_object_ids:
                final_id = f"{donor.mechanism_id}__{final_id}"
        rename[oid] = final_id
        taken_object_ids.add(final_id)
        objects.append(replace(donor_object_map[oid], object_id=final_id))

    morphisms: List[MorphismSpec] = list(recipient_morphisms)
    taken_morphism_ids: Set[str] = {m.morphism_id for m in morphisms}
    for m in transferred:
        final_id = m.morphism_id
        if final_id in taken_morphism_ids:
            final_id = f"{donor.mechanism_id}__{m.morphism_id}"
            while final_id in taken_morphism_ids:
                final_id = f"{donor.mechanism_id}__{final_id}"
        taken_morphism_ids.add(final_id)
        morphisms.append(
            replace(
                m,
                morphism_id=final_id,
                src=rename[m.src],
                dst=rename[m.dst],
                retained_from=m.retained_from or donor.mechanism_id,
            )
        )

    def _resolve_donor_endpoint(oid: str) -> str:
        if oid in rename:
            return rename[oid]
        if oid in donor_object_map:
            raise ValueError(f"donor object {oid!r} is not part of the transferred subdiagram")
        return oid

    entry = replace(entry_map, dst=_resolve_donor_endpoint(entry_map.dst))
    exit_ = replace(exit_map, src=_resolve_donor_endpoint(exit_map.src))
    if entry.dst not in {rename[oid] for oid in touched_objects}:
        raise ValueError("entry_map.dst must attach to an object inside the transferred subdiagram")
    if exit_.src not in {rename[oid] for oid in touched_objects}:
        raise ValueError("exit_map.src must attach to an object inside the transferred subdiagram")

    for link in (entry, exit_):
        _check_unique_morphism_id(link, taken_morphism_ids)
        morphisms.append(link)

    surviving_ids = {m.morphism_id for m in morphisms}
    surviving_claims = tuple(
        claim
        for claim in recipient.commutativity_claims
        if all(step in surviving_ids for step in claim.path_a + claim.path_b)
    )

    mutated = MechanismRecord(
        mechanism_id=new_mechanism_id,
        title=title or _default_title(recipient, "crossover", new_mechanism_id),
        door=recipient.door,
        source_ref=recipient.source_ref,
        objects=tuple(objects),
        morphisms=tuple(morphisms),
        entry_object=recipient.entry_object,
        exit_object=recipient.exit_object,
        commutativity_claims=surviving_claims,
        predeclared_test_criteria=recipient.predeclared_test_criteria,
        parent_mechanisms=(recipient.mechanism_id, donor.mechanism_id),
        mutation_operator="crossover",
    )
    mutated = _validate_or_raise(mutated, "crossover")
    if find_internal_path(mutated, mutated.entry_object, mutated.exit_object) is None:
        raise ValueError(
            f"crossover mutation {new_mechanism_id!r} leaves no entry->exit path from "
            f"{mutated.entry_object!r} to {mutated.exit_object!r}; "
            f"the graft must preserve mechanism composability"
        )
    return mutated


# ---------------------------------------------------------------------- audit
def fault_check_mutation(
    mutated: MechanismRecord, parents: Optional[Mapping[str, MechanismRecord]] = None,
) -> List[str]:
    """Independent fail-closed audit of a mutated record.

    Checks categorical diagram consistency, per-morphism provenance and
    domain-proof custody, recorded domains on every object, mutation lineage,
    and entry->exit reachability.
    """
    issues: List[str] = list(validate_mechanism_diagram(mutated))

    if not mutated.mutation_operator:
        issues.append("M0: record carries no mutation_operator")
    elif mutated.mutation_operator not in MUTATION_OPERATORS:
        issues.append(
            f"M1: mutation_operator {mutated.mutation_operator!r} is not one of {MUTATION_OPERATORS}"
        )

    if not mutated.parent_mechanisms:
        issues.append("M2: record carries no parent_mechanisms lineage")

    ancestors = set()
    if parents is not None:
        pending = list(mutated.parent_mechanisms)
        while pending:
            parent_id = pending.pop()
            if parent_id in parents and parent_id not in ancestors:
                ancestors.add(parent_id)
                pending.extend(parents[parent_id].parent_mechanisms)
        for parent_id in mutated.parent_mechanisms:
            if parent_id not in parents:
                issues.append(f"M3: missing accepted parent {parent_id!r}")
        if mutated.mutation_operator == "substitution":
            if len(mutated.parent_mechanisms) != 1:
                issues.append("M4: substitution requires exactly one parent mechanism")
            else:
                sub_parent = parents.get(mutated.parent_mechanisms[0])
                if sub_parent is not None:
                    unchanged_count = sum(
                        1
                        for m in mutated.morphisms
                        if m.retained_from in ancestors
                        and _retained_unchanged(mutated, m, parents[m.retained_from], ancestors=ancestors)
                    )
                    changed_count = len(mutated.morphisms) - unchanged_count
                    if len(mutated.morphisms) != len(sub_parent.morphisms) or changed_count != 1:
                        issues.append(
                            f"M4: substitution must replace exactly one morphism "
                            f"(changed={changed_count}, parent={len(sub_parent.morphisms)}, "
                            f"child={len(mutated.morphisms)})"
                        )

    for m in mutated.morphisms:
        if m.provenance not in PROVENANCE_TAGS:
            issues.append(f"P0: morphism {m.morphism_id!r} has invalid provenance {m.provenance!r}")
        if not m.domain_proof_id or not m.domain_proof_id.strip():
            issues.append(f"P1: morphism {m.morphism_id!r} lacks a domain_proof_id")
        if m.retained_from is not None:
            if not m.retained_from.strip():
                issues.append(f"P2: morphism {m.morphism_id!r} has an empty retained_from tag")
            elif m.retained_from == mutated.mechanism_id:
                issues.append(f"P3: morphism {m.morphism_id!r} claims retention from itself")
            elif parents is not None:
                parent = parents.get(m.retained_from)
                if m.retained_from not in ancestors or not _retained_unchanged(
                    mutated, m, parent, ancestors=ancestors
                ):
                    issues.append(f"P4: unverified retained law or domain {m.morphism_id!r}")
        elif parents is not None:
            for pid in ancestors:
                parent = parents[pid]
                if (any(p.domain_proof_id == m.domain_proof_id for p in parent.morphisms)
                        and not _retained_unchanged(mutated, m, parent, ancestors=ancestors)):
                    issues.append(f"P5: changed law {m.morphism_id!r} reuses a parent proof identifier")
                    break

    for obj in mutated.objects:
        if not obj.has_recorded_domain():
            issues.append(f"D0: object {obj.object_id!r} has no recorded domain condition")

    if find_internal_path(mutated, mutated.entry_object, mutated.exit_object) is None:
        issues.append(
            f"R0: no internal morphism path from entry {mutated.entry_object!r} "
            f"to exit {mutated.exit_object!r}"
        )

    return issues


def _retained_unchanged(child, law, parent, *, ancestors=()):
    """Crossover may namespace identifiers, but cannot alter the retained map."""
    objects = child.object_map()
    original = parent.object_map()
    prefixes = tuple(
        f"{pid}__"
        for pid in sorted({parent.mechanism_id, *child.parent_mechanisms, *ancestors}, key=len, reverse=True)
    )

    def matches(actual, expected):
        while actual != expected:
            stripped = None
            for prefix in prefixes:
                if actual.startswith(prefix):
                    stripped = actual[len(prefix):]
                    break
            if stripped is None:
                break
            actual = stripped
        return actual == expected

    for candidate in parent.morphisms:
        if not (matches(law.morphism_id, candidate.morphism_id)
                and matches(law.src, candidate.src) and matches(law.dst, candidate.dst)):
            continue
        normalized = replace(law, morphism_id=candidate.morphism_id, src=candidate.src,
                             dst=candidate.dst, retained_from=candidate.retained_from)
        if normalized != candidate:
            continue
        if all(k in objects and replace(objects[k], object_id=p) == original.get(p)
               for k, p in ((law.src, candidate.src), (law.dst, candidate.dst))):
            return True
    return False
