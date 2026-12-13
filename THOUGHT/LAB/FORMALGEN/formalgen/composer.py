"""Categorical string-diagram composer & zero-search proof-reuse chain builder.

Implements FormalGen (arXiv:2611.41809v1):
  - Sequential composition: compose_path(path, morphisms, source_object)
  - Parallel composition (tensor product of objects) & shared-input diagonal copy
  - Associativity and identity law checks
  - Conditional proof reuse and exact point obligations for a selected path.
    Record proof IDs provide provenance. The pipeline separately checks the
    arithmetic and reports any opaque steps.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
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
from .equations import Obligations, auxiliary_inputs, declared, literal
from .typing_and_feasibility import check_joint_feasibility, match_object_interfaces, point_in_domain, rational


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


def _tensor_condition(expr: str, side: str) -> str:
    """Rename operands on one side, preserving functions, qualifiers and decimal literals."""
    return re.sub(
        r"\b((?:(?:in|source|out)\.)?)([A-Za-z_]\w*)\b(?!\s*\()",
        lambda m: f"{m[1]}{side}_{m[2]}", expr,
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
            nonlin.append(replace(nlc, expr=_tensor_condition(nlc.expr, prefix)))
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
    # v1 identifies the diagram only. Existing experiment receipts pin this value.
    certificate_sha256: str
    bound_certificate_sha256: str
    scope: str
    exact_transfers: Tuple[Dict[str, str], ...]
    exact_states: Tuple[Dict[str, str], ...]
    bindings: Tuple[Tuple[Tuple[str, str], ...], ...]
    unresolved_conditions: Tuple[str, ...]
    opaque_laws: Tuple[str, ...]
    evaluated_laws: Tuple[str, ...]
    point_lean: str
    opaque_steps: Tuple[Tuple[str, str], ...] = ()
    interface_steps: Tuple[dict, ...] = ()
    observations: Tuple[dict, ...] = ()
    model_conflicts: Tuple[str, ...] = ()


def validate_mechanism_diagram(mech: MechanismRecord) -> List[str]:
    """Validate internal categorical consistency of a single mechanism record."""
    errors: List[str] = []
    omap = mech.object_map()
    mmap = mech.morphism_map()

    if len(omap) != len(mech.objects) or len(mmap) != len(mech.morphisms):
        errors.append("C7: duplicate object or morphism identifier")
    for obj in mech.objects:
        if len(obj.field_map()) != len(obj.fields):
            errors.append(f"C8: duplicate field on {obj.object_id!r}")
        if obj.witness is not None and len(obj.witness) != len(dict(obj.witness)):
            errors.append(f"C9: duplicate witness value on {obj.object_id!r}")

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
    *,
    aliases: Optional[Mapping[str, str]] = None,
    initial_state: Optional[Mapping[str, str | int | float]] = None,
) -> CertifiedChainProof:
    """Screen an ordered path and assemble the exact point obligations for Lean."""
    if len(mechanisms) < 1:
        raise ValueError("assemble_domain_chain_proof requires at least 1 mechanism")

    all_steps: List[str] = []
    all_proofs: List[str] = []
    all_assumptions: List[str] = []
    if internal_paths is not None and len(internal_paths) != len(mechanisms):
        raise ValueError("Expected an internal path for each mechanism")
    transfers = []
    bindings = []
    states = []
    obligations = Obligations()
    opaque_steps = []
    interface_steps = []
    incoming = None if initial_state is None else {k: rational(v) for k, v in initial_state.items()}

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

        # A linear solution proposes values for otherwise unconstrained fields.
        # Outputs of executable laws always take precedence over that proposal.
        proposal = {}
        if idx + 1 < len(mechanisms):
            nxt = mechanisms[idx + 1]
            donor_obj = mech.object_map()[mech.exit_object]
            recip_obj = nxt.object_map()[nxt.entry_object]
            tmatch = match_object_interfaces(donor_obj, recip_obj, aliases)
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
            bindings.append(tmatch.matched_bindings)
            proposal = {k: rational(v) for k, v in feas.exact_witness.items()}

        objects = mech.object_map()
        entry = objects[mech.entry_object]
        state = declared(entry) if incoming is None else incoming
        if not state and incoming is None:
            state = _domain_point(entry)
        obligations.domain(entry, state)
        states.append({k: str(v) for k, v in state.items()})
        for i, step in enumerate(composed.path):
            law = mmap[step]
            dst = objects[law.dst]
            computed = obligations.evaluate(law, state, dst, record=mech)
            if computed is None:
                opaque_steps.append((mech.mechanism_id, step))
                # This provides a domain witness only. It cannot establish
                # that an opaque law takes the preceding input to this point.
                if proposal and i == len(composed.path) - 1 and not dst.nonlinear_constraints:
                    computed = {f.name: proposal["d:" + f.name] for f in dst.fields}
                    source = "solver"
                else:
                    computed = declared(dst) or _domain_point(dst)
                    source = "declared" if dst.witness is not None else "solver"
                computed, checked = obligations.constrain_interface(mech, law, state, computed)
                interface_steps.append({
                    "mechanism_id": mech.mechanism_id, "morphism_id": step,
                    "input_matches_example": state == declared(objects[law.src]),
                    "checked_fields": checked,
                    "independent_fields": [f.name for f in dst.fields if f.name not in checked],
                    "independent_source": source if len(checked) < len(dst.fields) else None,
                })
                obligations.domain(dst, computed, state)
            obligations.guards(law, state, computed)
            state = computed
            states.append({k: str(v) for k, v in state.items()})

        if proposal:
            shared = {r: state[d] for d, r in bindings[-1]}
            incoming = {f.name: (shared[f.name] if f.name in shared else proposal["r:" + f.name])
                        for f in recip_obj.fields}
            if not point_in_domain(recip_obj, incoming):
                # The optional inputs or a duplicate-label binding may depend on
                # the real output. Solve again with that output held fixed.
                pinned = replace(donor_obj, fields=tuple(
                    replace(f, lower=state[f.name], upper=state[f.name], strict_lower=False, strict_upper=False)
                    for f in donor_obj.fields
                ))
                match = match_object_interfaces(pinned, recip_obj, aliases)
                if not match.all_required_filled:
                    raise ValueError(f"Computed output violates input typing of {recip_obj.object_id}")
                fit = check_joint_feasibility(pinned, recip_obj, match.matched_bindings)
                if not fit.exact_witness:
                    raise ValueError(f"Computed output violates {recip_obj.object_id}: {fit.reason}")
                bindings[-1] = match.matched_bindings
                shared = {r: state[d] for d, r in bindings[-1]}
                incoming = {f.name: (shared[f.name] if f.name in shared
                                     else rational(fit.exact_witness["r:" + f.name]))
                            for f in recip_obj.fields}
            for key, value in auxiliary_inputs(nxt).items():
                if key not in shared:
                    incoming[key] = value
                    obligations.model_assumptions.append(
                        f"{nxt.mechanism_id} uses its recorded {key} = {value} as an independent input."
                    )
            for d, r in bindings[-1]:
                obligations.checks.append(f"{literal(state[d])} = {literal(incoming[r])}")
            exact = {f"d:{k}": str(v) for k, v in state.items()}
            exact.update({f"r:{k}": str(v) for k, v in incoming.items() if k not in shared})
            transfers.append(exact)

    final_mech = mechanisms[-1]
    final_obj = final_mech.object_map()[final_mech.exit_object]
    if not final_obj.has_recorded_domain():
        raise ValueError(f"Final object {final_obj.object_id!r} lacks a stated domain condition")

    for assumption in obligations.model_assumptions:
        if assumption not in all_assumptions:
            all_assumptions.append(assumption)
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
    scope = ("linear_screen" if obligations.unresolved else
             "interface_witness" if obligations.opaque_laws else "equation_witness")
    bound = sha256_record({
        "schema": "formalgen.chain.v2", "diagram": payload, "scope": scope,
        "records": [m.sha256() for m in mechanisms], "bindings": bindings,
        "states": states, "transfers": transfers, "checks": obligations.checks,
        **({"supplements": obligations.supplements} if obligations.supplements else {}),
        **({"observations": obligations.observations} if obligations.observations else {}),
        **({"model_conflicts": obligations.model_conflicts} if obligations.model_conflicts else {}),
        "unresolved": obligations.unresolved, "opaque": obligations.opaque_laws,
    })
    return CertifiedChainProof(
        chain_id=chain_id,
        mechanisms=tuple(m.mechanism_id for m in mechanisms),
        morphism_steps=tuple(all_steps),
        reused_proof_ids=tuple(all_proofs),
        transfer_witnesses=tuple({k: float(rational(v)) for k, v in row.items()} for row in transfers),
        combined_assumptions=tuple(all_assumptions),
        final_object=f"{final_mech.mechanism_id}.{final_mech.exit_object}",
        zero_search_assembled=True,
        certificate_sha256=sha256_record(payload),
        bound_certificate_sha256=bound,
        scope=scope,
        exact_transfers=tuple(transfers),
        exact_states=tuple(states),
        bindings=tuple(bindings),
        unresolved_conditions=tuple(obligations.unresolved),
        opaque_laws=tuple(obligations.opaque_laws),
        evaluated_laws=tuple(obligations.evaluated_laws),
        point_lean=obligations.lean(bound),
        opaque_steps=tuple(opaque_steps),
        interface_steps=tuple(interface_steps),
        observations=tuple(obligations.observations),
        model_conflicts=tuple(obligations.model_conflicts),
    )


def _domain_point(obj: ObjectSpec):
    result = check_joint_feasibility(obj, obj, [(f.name, f.name) for f in obj.fields])
    if not result.exact_witness:
        raise ValueError(f"No valid witness for {obj.object_id}: {result.reason}")
    return {f.name: rational(result.exact_witness["d:" + f.name]) for f in obj.fields}
