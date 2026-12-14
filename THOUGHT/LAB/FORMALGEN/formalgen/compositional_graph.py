"""Cross-mechanism compositional compatibility graph (FormalGen Fig. 5).

Builds the nested edge hierarchy used by FormalGen (arXiv:2611.41809v1):

  KG edges            -- a directed object pair shares at least one normalized
                         label N(l_x) ("knowledge-graph"-style lexical link);
  typed edges         -- the pair also shares an exact field signature
                         s(x) = (N(l_x), d_x, c_x), i.e. at least one typed
                         binding exists;
  compositional edges -- every required input of the recipient object is filled
                         by a typed binding AND the merged domains admit an
                         exactly rational-verified joint witness state.

The graph screens multi-mechanism paths (length 2..N) over exit-to-entry
edges. The pipeline invokes Lean separately for each selected path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .composer import assemble_domain_chain_proof
from .schema import MechanismRecord, ObjectSpec
from .typing_and_feasibility import (
    FeasibilityResult,
    TypingMatchReport,
    check_joint_feasibility,
    match_object_interfaces,
)

_MAX_CHAIN_EXPANSIONS = 50_000
_SAMPLE_CHAIN_LIMIT = 20
_REJECTED_SAMPLE_LIMIT = 20


@dataclass(frozen=True)
class DirectedConnection:
    """One evaluated donor-object -> recipient-object interface transfer.

    ``label_matches`` counts recipient fields whose normalized label also
    appears on the donor object; ``typed_matches`` counts exact signature
    matches and ``matched_bindings`` records the concrete (donor_field,
    recipient_field) pairs used for the joint feasibility solve.
    """

    donor_mechanism: str
    donor_object: str
    recipient_mechanism: str
    recipient_object: str
    label_matches: int
    typed_matches: int
    all_required_filled: bool
    matched_bindings: Tuple[Tuple[str, str], ...]
    joint_feasible: bool
    feasibility_reason: str
    witness: Optional[Dict[str, float]]
    exact_rational_verified: bool
    omitted_nonlinear_constraints: Tuple[str, ...] = ()
    lp_solves: int = 0

    @property
    def is_compositional(self) -> bool:
        """A pair is compositional only when typing AND feasibility both pass."""
        return self.all_required_filled and self.joint_feasible

    @property
    def tier(self) -> str:
        if self.is_compositional:
            return "compositional"
        if self.typed_matches > 0:
            return "typed"
        if self.label_matches > 0:
            return "kg"
        return "none"

    def to_dict(self) -> Dict[str, object]:
        return {
            "donor_mechanism": self.donor_mechanism,
            "donor_object": self.donor_object,
            "recipient_mechanism": self.recipient_mechanism,
            "recipient_object": self.recipient_object,
            "label_matches": self.label_matches,
            "typed_matches": self.typed_matches,
            "all_required_filled": self.all_required_filled,
            "matched_bindings": [[d, r] for d, r in self.matched_bindings],
            "joint_feasible": self.joint_feasible,
            "feasibility_reason": self.feasibility_reason,
            "witness": dict(self.witness) if self.witness is not None else None,
            "exact_rational_verified": self.exact_rational_verified,
            "omitted_nonlinear_constraints": list(self.omitted_nonlinear_constraints),
            "tier": self.tier,
        }


def _fraction(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


class CompositionalGraph:
    """Directed cross-mechanism object graph with nested KG/typed/compositional tiers."""

    def __init__(
        self,
        mechanisms: Sequence[MechanismRecord],
        aliases: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.mechanisms: Tuple[MechanismRecord, ...] = tuple(mechanisms)
        self.aliases = aliases
        self._by_id: Dict[str, MechanismRecord] = {}
        for mech in self.mechanisms:
            if mech.mechanism_id in self._by_id:
                raise ValueError(f"Duplicate mechanism_id {mech.mechanism_id!r} in compositional graph")
            self._by_id[mech.mechanism_id] = mech

        self.connections: Tuple[DirectedConnection, ...] = tuple(self._evaluate_all(aliases))
        self.kg_edges: Tuple[DirectedConnection, ...] = tuple(
            c for c in self.connections if c.label_matches > 0
        )
        self.typed_edges: Tuple[DirectedConnection, ...] = tuple(
            c for c in self.connections if c.typed_matches > 0
        )
        self.compositional_edges: Tuple[DirectedConnection, ...] = tuple(
            c for c in self.connections if c.is_compositional
        )

        # Boundary-indexed view used for chain enumeration: donor exit -> recipient entry.
        self._boundary_links: Dict[Tuple[str, str], DirectedConnection] = {}
        for conn in self.compositional_edges:
            donor = self._by_id[conn.donor_mechanism]
            recipient = self._by_id[conn.recipient_mechanism]
            if conn.donor_object != donor.exit_object or conn.recipient_object != recipient.entry_object:
                continue
            self._boundary_links.setdefault((conn.donor_mechanism, conn.recipient_mechanism), conn)

    # ------------------------------------------------------------------ build
    def _evaluate_all(self, aliases: Optional[Mapping[str, str]]) -> List[DirectedConnection]:
        connections: List[DirectedConnection] = []
        for donor in self.mechanisms:
            for recipient in self.mechanisms:
                if donor.mechanism_id == recipient.mechanism_id:
                    continue
                for donor_obj in donor.objects:
                    for recipient_obj in recipient.objects:
                        connections.append(
                            self._evaluate_pair(donor, donor_obj, recipient, recipient_obj, aliases)
                        )
        return connections

    def _evaluate_pair(
        self,
        donor: MechanismRecord,
        donor_obj: ObjectSpec,
        recipient: MechanismRecord,
        recipient_obj: ObjectSpec,
        aliases: Optional[Mapping[str, str]],
    ) -> DirectedConnection:
        try:
            report: TypingMatchReport = match_object_interfaces(donor_obj, recipient_obj, aliases=aliases)
            # Missing inputs cannot be repaired by an LP. Preserve the typing
            # diagnostics and distinguish an untested pair from an infeasible one.
            if report.all_required_filled:
                feasibility = check_joint_feasibility(donor_obj, recipient_obj, report.matched_bindings)
            else:
                feasibility = FeasibilityResult(False, "not_evaluated_incomplete_typing", None, False, ())
        except ValueError as exc:
            # Fail closed: an invalid interface never becomes a compositional edge.
            return DirectedConnection(
                donor_mechanism=donor.mechanism_id,
                donor_object=donor_obj.object_id,
                recipient_mechanism=recipient.mechanism_id,
                recipient_object=recipient_obj.object_id,
                label_matches=0,
                typed_matches=0,
                all_required_filled=False,
                matched_bindings=(),
                joint_feasible=False,
                feasibility_reason=f"interface_evaluation_error:{exc}",
                witness=None,
                exact_rational_verified=False,
            )

        return DirectedConnection(
            donor_mechanism=donor.mechanism_id,
            donor_object=donor_obj.object_id,
            recipient_mechanism=recipient.mechanism_id,
            recipient_object=recipient_obj.object_id,
            label_matches=report.label_only_matches,
            typed_matches=report.typed_matches,
            all_required_filled=report.all_required_filled,
            matched_bindings=report.matched_bindings,
            joint_feasible=feasibility.feasible,
            feasibility_reason=feasibility.reason,
            witness=dict(feasibility.witness) if feasibility.witness is not None else None,
            exact_rational_verified=feasibility.exact_rational_verified,
            omitted_nonlinear_constraints=feasibility.omitted_nonlinear_constraints,
            lp_solves=report.lp_solves + feasibility.lp_solves,
        )

    # -------------------------------------------------------------- benchmark
    def probe_interface(self, mechanism_id: str, donor: str, recipient: str) -> DirectedConnection:
        """Apply the graph screen to a same-record control without adding an edge."""
        mech = self._by_id[mechanism_id]
        objects = mech.object_map()
        return self._evaluate_pair(mech, objects[donor], mech, objects[recipient], self.aliases)

    def benchmark_pruning(self) -> Dict[str, object]:
        """Screen counts. Legacy precision keys measure retention, not accuracy."""
        total = len(self.connections)
        kg_count = len(self.kg_edges)
        typed_count = len(self.typed_edges)
        comp_count = len(self.compositional_edges)
        exact_comp_count = sum(1 for c in self.compositional_edges if c.exact_rational_verified)
        return {
            "total_directed_object_pairs": total,
            "kg_edge_count": kg_count,
            "typed_edge_count": typed_count,
            "compositional_edge_count": comp_count,
            "feasibility_checks": sum(c.all_required_filled for c in self.typed_edges),
            "lp_solve_count": sum(c.lp_solves for c in self.connections),
            "boundary_edges_with_omissions": sum(
                bool(c.omitted_nonlinear_constraints) for c in self._boundary_links.values()
            ),
            "linear_witness_fraction": _fraction(exact_comp_count, comp_count),
            "kg_retention_fraction": _fraction(comp_count, kg_count),
            "typed_retention_fraction": _fraction(comp_count, typed_count),
            "typing_pruning_fraction": 1.0 - _fraction(typed_count, total),
            "compositional_pruning_fraction": 1.0 - _fraction(comp_count, total),
            "kg_precision": _fraction(comp_count, kg_count),
            "typed_precision": _fraction(comp_count, typed_count),
            "compositional_precision": _fraction(exact_comp_count, comp_count),
        }

    # ----------------------------------------------------------------- chains
    def _adjacency(self) -> Dict[str, List[str]]:
        adjacency: Dict[str, List[str]] = {mid: [] for mid in self._by_id}
        for donor_id, recipient_id in self._boundary_links:
            adjacency[donor_id].append(recipient_id)
        for targets in adjacency.values():
            targets.sort()
        return adjacency

    def enumerate_certified_chains(
        self, max_length: int = 3, max_chains: int = 500, *, include_paths: bool = False
    ) -> Dict[str, object]:
        """Screen candidate chains of distinct mechanisms without invoking Lean.

        A chain is a sequence of 2..``max_length`` distinct mechanisms whose
        consecutive boundary is a compositional ``exit_object -> entry_object``
        edge. The historical method and JSON names remain available for replay.
        With include_paths, return every screened sequence and its witness
        digest for independent reassembly by FormalGenPipeline.certify_chain.
        The display sample remains bounded in either mode.
        """
        if max_length < 2:
            raise ValueError("max_length must be >= 2 (a chain needs at least two mechanisms)")
        if max_chains < 1:
            raise ValueError("max_chains must be >= 1")

        adjacency = self._adjacency()
        chains_by_length: Dict[str, int] = {str(n): 0 for n in range(2, max_length + 1)}
        total_certified = 0
        sample_chains: List[Dict[str, object]] = []
        screened_paths: List[Dict[str, object]] = []
        rejected_samples: List[Dict[str, object]] = []
        rejected_count = 0
        truncated = False
        expansions = 0
        sample_limit = min(_SAMPLE_CHAIN_LIMIT, max_chains)
        members: set[str] = set()
        unresolved_count = 0

        def visit(current: str, chain: List[str]) -> None:
            nonlocal total_certified, rejected_count, truncated, expansions, unresolved_count
            if truncated:
                return
            if len(chain) >= 2:
                sequence = tuple(chain)
                try:
                    proof = assemble_domain_chain_proof(
                        [self._by_id[mid] for mid in sequence], aliases=self.aliases
                    )
                    if proof.model_conflicts:
                        raise ValueError(" | ".join(proof.model_conflicts))
                except (ValueError, ArithmeticError) as exc:
                    rejected_count += 1
                    if len(rejected_samples) < _REJECTED_SAMPLE_LIMIT:
                        rejected_samples.append(
                            {"mechanisms": list(sequence), "reason": str(exc)}
                        )
                else:
                    if total_certified >= max_chains:
                        truncated = True
                        return
                    total_certified += 1
                    members.update(sequence)
                    unresolved_count += bool(proof.unresolved_conditions)
                    if include_paths:
                        screened_paths.append({
                            "mechanisms": list(sequence),
                            "bound_certificate_sha256": proof.bound_certificate_sha256,
                        })
                    chains_by_length[str(len(sequence))] = chains_by_length.get(str(len(sequence)), 0) + 1
                    if len(sample_chains) < sample_limit:
                        sample_chains.append(
                            {
                                "chain_id": proof.chain_id,
                                "mechanisms": list(proof.mechanisms),
                                "length": len(sequence),
                                "final_object": proof.final_object,
                                "certificate_sha256": proof.certificate_sha256,
                                "bound_certificate_sha256": proof.bound_certificate_sha256,
                                "scope": proof.scope,
                                "unresolved_conditions": list(proof.unresolved_conditions),
                                "reused_proof_count": len(proof.reused_proof_ids),
                            }
                        )
            if len(chain) >= max_length:
                return
            for nxt in adjacency.get(current, ()):  # chain mechanisms must be distinct
                if nxt in chain:
                    continue
                expansions += 1
                if expansions > _MAX_CHAIN_EXPANSIONS:
                    truncated = True
                    return
                chain.append(nxt)
                visit(nxt, chain)
                chain.pop()

        for start in sorted(self._by_id):
            visit(start, [start])
            if truncated:
                break

        # Every member of a longer chain occurs in a two-mechanism subpath.
        # When traversal is capped, finish the membership check independently.
        if truncated:
            for pair in sorted(self._boundary_links):
                if members.issuperset(pair):
                    continue
                try:
                    proof = assemble_domain_chain_proof([self._by_id[k] for k in pair], aliases=self.aliases)
                    if proof.model_conflicts:
                        continue
                except (ValueError, ArithmeticError):
                    continue
                members.update(pair)
        return {
            "max_length": max_length,
            "chain_scope": "screened_candidates",
            "chained_mechanisms": sorted(members),
            "screened_chain_count": total_certified,
            "chains_with_unresolved_conditions": unresolved_count,
            "max_chains": max_chains,
            "truncated": truncated,
            "mechanisms_considered": len(self._by_id),
            "compositional_boundary_edges": len(self._boundary_links),
            "chains_by_length": chains_by_length,
            "total_certified_chains": total_certified,
            "rejected_chain_count": rejected_count,
            "rejected_samples": rejected_samples,
            "sample_chains": sample_chains,
            **({"screened_paths": screened_paths} if include_paths else {}),
        }
