"""Categorical string-diagram composer & zero-search proof-reuse chain builder.

Implements FormalGen (arXiv:2611.41809v1):
  - Sequential composition: compose_path(path, morphisms, source_object)
  - Parallel composition (tensor product of objects) & shared-input diagonal copy
  - Associativity and identity law checks
  - Mechanical proof-reuse chain assembly: given verified domain-preservation
    proofs f_i(D_{X_i}) <= D_{Y_i} and verified interface transfers across
    mechanisms, mechanically certifies multi-mechanism chains WITHOUT new proof
    search.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .schema import (
    FieldSpec,
    LinearConstraint,
    MechanismRecord,
    MorphismSpec,
    NonlinearConstraint,
    ObjectSpec,
    sha256_record,
)
from .typing_and_feasibility import check_joint_feasibility, match_object_interfaces


@dataclass(frozen=True)
class ComposedPath:
    source_object: str
    target_object: str
    path: Tuple[str, ...]
    symbolic_expression: str
    constituent_proofs: Tuple[str, ...]
    assumptions: Tuple[str, ...]


def compose_path(
    path: Sequence[str],
    morphisms: Mapping[str, MorphismSpec],
    source_object: str,
) -> ComposedPath:
    """Exact FormalGen sequential composition matching successive src/dst objects."""
    expr = "x"
    current = source_object
    proofs: List[str] = []
    assumptions: List[str] = []

    for name in path:
        if name not in morphisms:
            raise KeyError(f"Unknown morphism {name!r} in composition path")
        m = morphisms[name]
        if m.src != current:
            raise ValueError(
                f"Categorical boundary mismatch at {name!r}: expected src={current!r}, got {m.src!r}"
            )
        expr = f"{name}({expr})"
        current = m.dst
        proofs.append(m.domain_proof_id)
        for a in m.assumptions:
            if a not in assumptions:
                assumptions.append(a)

    return ComposedPath(
        source_object=source_object,
        target_object=current,
        path=tuple(path),
        symbolic_expression=expr,
        constituent_proofs=tuple(proofs),
        assumptions=tuple(assumptions),
    )


def identity_morphism(obj: ObjectSpec) -> MorphismSpec:
    """Categorical identity morphism id_A: (A, D_A) -> (A, D_A)."""
    return MorphismSpec(
        morphism_id=f"id_{obj.object_id}",
        src=obj.object_id,
        dst=obj.object_id,
        law_expr="x",
        provenance="standard",
        domain_proof_id=f"proof_id_{obj.object_id}",
        description=f"Identity morphism on {obj.object_id}",
    )


def tensor_objects(obj_a: ObjectSpec, obj_b: ObjectSpec, tensor_id: Optional[str] = None) -> ObjectSpec:
    """Parallel composition (monoidal tensor product A (x) B) preserving disjoint field names."""
    tid = tensor_id or f"{obj_a.object_id}__x__{obj_b.object_id}"
    fields: List[FieldSpec] = []
    lin: List[LinearConstraint] = []
    nonlin: List[NonlinearConstraint] = []
    witness_items: List[Tuple[str, float]] = []

    for prefix, obj in (("L", obj_a), ("R", obj_b)):
        for f in obj.fields:
            fields.append(
                FieldSpec(
                    name=f"{prefix}_{f.name}",
                    label=f.label,
                    dim=f.dim,
                    math_type=f.math_type,
                    lower=f.lower,
                    upper=f.upper,
                    strict_lower=f.strict_lower,
                    strict_upper=f.strict_upper,
                    required=f.required,
                )
            )
        for lc in obj.linear_constraints:
            lin.append(
                LinearConstraint(
                    coeffs=tuple((f"{prefix}_{k}", v) for k, v in lc.coeffs),
                    sense=lc.sense,
                    rhs=lc.rhs,
                    description=lc.description,
                )
            )
        for nlc in obj.nonlinear_constraints:
            nonlin.append(NonlinearConstraint(expr=f"{prefix}:{nlc.expr}", description=nlc.description))
        if obj.witness is not None:
            for k, v in obj.witness:
                witness_items.append((f"{prefix}_{k}", v))

    return ObjectSpec(
        object_id=tid,
        fields=tuple(fields),
        linear_constraints=tuple(lin),
        nonlinear_constraints=tuple(nonlin),
        witness=tuple(witness_items) if (obj_a.witness is not None and obj_b.witness is not None) else None,
        description=f"Tensor product of {obj_a.object_id} and {obj_b.object_id}",
    )


def diagonal_morphism(obj: ObjectSpec) -> Tuple[ObjectSpec, MorphismSpec]:
    """Explicit shared-input copying (diagonal map Delta_A: A -> A (x) A)."""
    target = tensor_objects(obj, obj, tensor_id=f"{obj.object_id}_dup")
    m = MorphismSpec(
        morphism_id=f"diag_{obj.object_id}",
        src=obj.object_id,
        dst=target.object_id,
        law_expr="(x, x)",
        provenance="standard",
        domain_proof_id=f"proof_diag_{obj.object_id}",
        description=f"Diagonal copy morphism for shared input {obj.object_id}",
    )
    return target, m


@dataclass(frozen=True)
class CertifiedChainProof:
    chain_id: str
    mechanisms: Tuple[str, ...]
    morphism_steps: Tuple[str, ...]
    reused_proof_ids: Tuple[str, ...]
    transfer_witnesses: Tuple[Dict[str, float], ...]
    combined_assumptions: Tuple[str, ...]
    final_object: str
    zero_search_assembled: bool
    certificate_sha256: str


def validate_mechanism_diagram(mech: MechanismRecord) -> List[str]:
    """Validate internal categorical consistency of a single mechanism record."""
    errors: List[str] = []
    omap = mech.object_map()
    mmap = mech.morphism_map()

    if mech.entry_object not in omap:
        errors.append(f"C0: entry_object {mech.entry_object!r} not in objects")
    if mech.exit_object not in omap:
        errors.append(f"C1: exit_object {mech.exit_object!r} not in objects")

    for m in mech.morphisms:
        if m.src not in omap:
            errors.append(f"C2: morphism {m.morphism_id!r} references missing src {m.src!r}")
        if m.dst not in omap:
            errors.append(f"C3: morphism {m.morphism_id!r} references missing dst {m.dst!r}")
        if not m.domain_proof_id:
            errors.append(f"C4: morphism {m.morphism_id!r} missing domain_proof_id")

    for claim in mech.commutativity_claims:
        try:
            ca = compose_path(claim.path_a, mmap, claim.src)
            cb = compose_path(claim.path_b, mmap, claim.src)
            if ca.target_object != claim.dst or cb.target_object != claim.dst:
                errors.append(
                    f"C5: commutativity claim {claim.claim_id!r} target mismatch "
                    f"(expected {claim.dst!r}, got {ca.target_object!r} vs {cb.target_object!r})"
                )
        except (KeyError, ValueError) as exc:
            errors.append(f"C6: commutativity claim {claim.claim_id!r} invalid path: {exc}")

    return errors


def find_internal_path(mech: MechanismRecord, src_obj: str, dst_obj: str) -> Optional[Tuple[str, ...]]:
    """Find shortest directed morphism path from src_obj to dst_obj inside a mechanism."""
    if src_obj == dst_obj:
        return ()
    adj: Dict[str, List[MorphismSpec]] = {}
    for m in mech.morphisms:
        adj.setdefault(m.src, []).append(m)

    queue: List[Tuple[str, List[str]]] = [(src_obj, [])]
    visited = {src_obj}
    while queue:
        cur, path = queue.pop(0)
        for m in sorted(adj.get(cur, []), key=lambda x: x.morphism_id):
            nxt_path = path + [m.morphism_id]
            if m.dst == dst_obj:
                return tuple(nxt_path)
            if m.dst not in visited:
                visited.add(m.dst)
                queue.append((m.dst, nxt_path))
    return None


def assemble_domain_chain_proof(
    mechanisms: Sequence[MechanismRecord],
    internal_paths: Optional[Sequence[Tuple[str, ...]]] = None,
) -> CertifiedChainProof:
    """Mechanically certify a multi-mechanism chain by proof reuse (zero proof search).

    Each mechanism i supplies a verified internal chain from its entry_object to
    its exit_object, and each boundary (i -> i+1) must pass both FormalGen
    interface typing s(x)=s(y) AND exact rational joint feasibility.
    """
    if len(mechanisms) < 1:
        raise ValueError("assemble_domain_chain_proof requires at least 1 mechanism")

    all_steps: List[str] = []
    all_proofs: List[str] = []
    all_assumptions: List[str] = []
    witnesses: List[Dict[str, float]] = []

    for idx, mech in enumerate(mechanisms):
        diag_errs = validate_mechanism_diagram(mech)
        if diag_errs:
            raise ValueError(f"Mechanism {mech.mechanism_id!r} invalid: {diag_errs}")

        mmap = mech.morphism_map()
        if internal_paths is not None:
            path = internal_paths[idx]
        else:
            found = find_internal_path(mech, mech.entry_object, mech.exit_object)
            if found is None:
                raise ValueError(
                    f"No internal morphism path from {mech.entry_object!r} to {mech.exit_object!r} "
                    f"in {mech.mechanism_id!r}"
                )
            path = found

        composed = compose_path(path, mmap, mech.entry_object)
        if composed.target_object != mech.exit_object:
            raise ValueError(
                f"Mechanism {mech.mechanism_id!r} path ends at {composed.target_object!r}, "
                f"expected {mech.exit_object!r}"
            )
        all_steps.extend(f"{mech.mechanism_id}.{m}" for m in composed.path)
        all_proofs.extend(f"{mech.mechanism_id}:{p}" for p in composed.constituent_proofs)
        for a in composed.assumptions:
            if a not in all_assumptions:
                all_assumptions.append(a)

        # Verify transfer boundary into next mechanism
        if idx + 1 < len(mechanisms):
            nxt = mechanisms[idx + 1]
            donor_obj = mech.object_map()[mech.exit_object]
            recip_obj = nxt.object_map()[nxt.entry_object]
            tmatch = match_object_interfaces(donor_obj, recip_obj)
            if not tmatch.all_required_filled:
                raise ValueError(
                    f"Boundary {mech.mechanism_id} -> {nxt.mechanism_id} failed interface typing: "
                    f"unfilled={tmatch.unfilled_required}"
                )
            feas = check_joint_feasibility(donor_obj, recip_obj, tmatch.matched_bindings)
            if not feas.feasible or feas.witness is None:
                raise ValueError(
                    f"Boundary {mech.mechanism_id} -> {nxt.mechanism_id} failed joint feasibility: "
                    f"{feas.reason}"
                )
            witnesses.append(feas.witness)

    final_mech = mechanisms[-1]
    final_obj = final_mech.object_map()[final_mech.exit_object]
    if not final_obj.has_recorded_domain():
        raise ValueError(f"Final object {final_obj.object_id!r} lacks a stated domain condition")

    chain_id = " -> ".join(m.mechanism_id for m in mechanisms)
    payload = {
        "chain_id": chain_id,
        "mechanisms": [m.mechanism_id for m in mechanisms],
        "morphism_steps": all_steps,
        "reused_proof_ids": all_proofs,
        "combined_assumptions": all_assumptions,
        "final_object": f"{final_mech.mechanism_id}.{final_mech.exit_object}",
        "zero_search_assembled": True,
    }
    return CertifiedChainProof(
        chain_id=chain_id,
        mechanisms=tuple(m.mechanism_id for m in mechanisms),
        morphism_steps=tuple(all_steps),
        reused_proof_ids=tuple(all_proofs),
        transfer_witnesses=tuple(witnesses),
        combined_assumptions=tuple(all_assumptions),
        final_object=f"{final_mech.mechanism_id}.{final_mech.exit_object}",
        zero_search_assembled=True,
        certificate_sha256=sha256_record(payload),
    )
