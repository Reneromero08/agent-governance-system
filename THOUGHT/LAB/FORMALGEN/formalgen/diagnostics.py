"""Compositional health & evidence-custody diagnostics for FormalGen theory directories.

Implements Lauren Tan's diagnostic guardrail philosophy for scientific FormalGen
payloads: instead of silently letting a frontier directory accumulate isolated
mechanism islands, unchained evidence receipts, or zero-assumption provenance
inflation, this module emits concrete, actionable diagnostics naming the exact
wire, bound conflict, or receipt linkage fix.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .compositional_graph import CompositionalGraph
from .pipeline import _load_receipt_module
from .schema import MechanismRecord
from .typing_and_feasibility import match_object_interfaces


def _extract_receipts(obj: Any, prefix: str = "") -> List[tuple[str, Dict[str, Any]]]:
    found: List[tuple[str, Dict[str, Any]]] = []
    if isinstance(obj, dict):
        if obj.get("schema") == "thought.catalytic_receipt.v1":
            found.append((prefix or "$", obj))
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            found.extend(_extract_receipts(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_extract_receipts(v, f"{prefix}[{i}]"))
    return found


def audit_evidence_file(evidence_path: Path) -> List[str]:
    """Fail-closed custody check for a single evidence_*.json file in a FormalGen directory."""
    ef = Path(evidence_path)
    errors: List[str] = []
    try:
        data = json.loads(ef.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"FG-REC-001: {ef.name}: unreadable JSON ({exc})"]

    receipts = _extract_receipts(data)
    if not receipts:
        return [
            f"FG-REC-002: {ef.name}: missing thought.catalytic_receipt.v1. "
            "Seal with `formalgen.certify_mechanism_with_evidence(mech_json, evidence_dict, numerical_tests=...)`."
        ]

    lab_rec = _load_receipt_module()
    for rpath, rcpt in receipts:
        errs = lab_rec.verify_receipt(rcpt)
        if errs:
            errors.append(f"FG-REC-001: {ef.name}[{rpath}]: invalid receipt ({errs})")
            continue
        if not str(rcpt.get("parent_receipt_hash", "")).strip():
            errors.append(
                f"FG-REC-003: {ef.name}[{rpath}]: empty `parent_receipt_hash` (unchained receipt). "
                "Seal with `formalgen.certify_mechanism_with_evidence(mech_json, evidence_dict, numerical_tests=...)`."
            )
        meta = rcpt.get("metadata") or {}
        if not (meta.get("mechanism_id") and meta.get("lean_lock_sha256")):
            errors.append(
                f"FG-REC-004: {ef.name}[{rpath}]: missing `metadata.mechanism_id` or `metadata.lean_lock_sha256`. "
                "Seal with `formalgen.certify_mechanism_with_evidence(...)` to bind evidence to its Lean lock."
            )
    return errors


def audit_theory_directory(
    directory: Path,
    mechanisms: Sequence[MechanismRecord],
    *,
    max_chain_length: int = 4,
    max_near_misses: int = 12,
) -> Dict[str, Any]:
    """Audit compositional connectivity, provenance honesty, and evidence receipt chaining."""
    dir_path = Path(directory).resolve()
    mech_list = list(mechanisms)
    mech_by_id = {m.mechanism_id: m for m in mech_list}

    graph = CompositionalGraph(mech_list)
    bench = graph.benchmark_pruning()
    chains_info = graph.enumerate_certified_chains(max_length=max_chain_length, max_chains=200)

    chained_ids = set()
    for ch in chains_info.get("sample_chains", []):
        for mid in ch.get("mechanisms", []):
            chained_ids.add(mid)
    all_ids = sorted(mech_by_id.keys())
    isolated_ids = [mid for mid in all_ids if mid not in chained_ids]

    # Collect actionable near-miss connections (typed_matches > 0 but blocked by unfilled inputs or bounds)
    near_misses: List[Dict[str, Any]] = []
    for edge in graph.typed_edges:
        if edge.is_compositional:
            continue
        donor_m = mech_by_id.get(edge.donor_mechanism)
        recip_m = mech_by_id.get(edge.recipient_mechanism)
        if donor_m is None or recip_m is None:
            continue
        is_boundary = (
            edge.donor_object == donor_m.exit_object
            and edge.recipient_object == recip_m.entry_object
        )
        # Prioritize exit -> entry boundary near-misses first
        if edge.all_required_filled:
            reason = edge.feasibility_reason
        else:
            d_obj = donor_m.object_map()[edge.donor_object]
            r_obj = recip_m.object_map()[edge.recipient_object]
            tmatch = match_object_interfaces(d_obj, r_obj)
            reason = f"missing_required={list(tmatch.unfilled_required)}"
        near_misses.append(
            {
                "donor": f"{edge.donor_mechanism}.{edge.donor_object}",
                "recipient": f"{edge.recipient_mechanism}.{edge.recipient_object}",
                "is_exit_to_entry": is_boundary,
                "typed_matches": edge.typed_matches,
                "all_required_filled": edge.all_required_filled,
                "joint_feasible": edge.joint_feasible,
                "reason": reason,
            }
        )
    near_misses.sort(
        key=lambda item: (
            not item["is_exit_to_entry"],
            not item["all_required_filled"],
            -item["typed_matches"],
            item["donor"],
            item["recipient"],
        )
    )

    # Provenance distribution across all morphisms
    prov_counts: Dict[str, int] = {"source": 0, "derived": 0, "standard": 0, "assumed": 0}
    for m in mech_list:
        for mor in m.morphisms:
            prov_counts[mor.provenance] = prov_counts.get(mor.provenance, 0) + 1

    # Evidence receipt custody audit across nested evidence_*.json files
    lab_rec = _load_receipt_module()
    _skip_parts = {"_meta", "_archive", "__pycache__", ".lake", ".git"}
    evidence_files = (
        sorted(
            p
            for p in dir_path.rglob("evidence_*.json")
            if p.is_file() and not (_skip_parts & set(p.relative_to(dir_path).parts))
        )
        if dir_path.is_dir()
        else []
    )
    ev_summary = {
        "files_scanned": len(evidence_files),
        "valid_receipts": 0,
        "invalid_receipts": [],
        "unchained_receipts": [],
        "unlinked_evidence": [],
        "missing_receipt_files": [],
    }
    for ef in evidence_files:
        try:
            data = json.loads(ef.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            ev_summary["invalid_receipts"].append(f"{ef.name}: unreadable JSON ({exc})")
            continue
        receipts = _extract_receipts(data)
        if not receipts:
            ev_summary["missing_receipt_files"].append(ef.name)
            continue
        for rpath, rcpt in receipts:
            errs = lab_rec.verify_receipt(rcpt)
            if errs:
                ev_summary["invalid_receipts"].append(f"{ef.name}[{rpath}]: {errs}")
                continue
            ev_summary["valid_receipts"] += 1
            if not str(rcpt.get("parent_receipt_hash", "")).strip():
                ev_summary["unchained_receipts"].append(ef.name)
            meta = rcpt.get("metadata") or {}
            if not (meta.get("mechanism_id") and meta.get("lean_lock_sha256")):
                ev_summary["unlinked_evidence"].append(ef.name)

    advisories: List[str] = []
    strict_failures: List[str] = []

    if len(mech_list) >= 2 and chains_info["total_certified_chains"] == 0:
        msg = (
            f"FG-COMP-001: {len(mech_list)} mechanisms in `{dir_path.name}` form 0 certified "
            "exit->entry chains (isolated islands). Align shared exit/entry wire labels via "
            "`python3 THOUGHT/LAB/FORMALGEN/cli.py wires` and resolve near-miss required inputs "
            "or bound conflicts."
        )
        advisories.append(msg)
        strict_failures.append(msg)

    if len(mech_list) >= 5 and prov_counts.get("assumed", 0) == 0:
        advisories.append(
            f"FG-PROV-001: 0/{sum(prov_counts.values())} morphisms across {len(mech_list)} "
            "mechanisms are tagged `provenance='assumed'`. Tag model-dependent/conjectured "
            "couplings as `assumed` so numerical failures pinpoint fragile hypotheses."
        )

    if ev_summary["invalid_receipts"]:
        msg = f"FG-REC-001: invalid canonical receipts detected: {ev_summary['invalid_receipts'][:5]}"
        advisories.append(msg)
        strict_failures.append(msg)

    if ev_summary["missing_receipt_files"]:
        msg = (
            f"FG-REC-002: {len(ev_summary['missing_receipt_files'])} evidence file(s) lack "
            "thought.catalytic_receipt.v1. Use `certify_mechanism_with_evidence(...)`."
        )
        advisories.append(msg)
        strict_failures.append(msg)

    if ev_summary["unchained_receipts"]:
        msg = (
            f"FG-REC-003: {len(ev_summary['unchained_receipts'])}/{ev_summary['files_scanned']} "
            "evidence receipts have empty `parent_receipt_hash` (not chained to a FormalGen Lean "
            "certificate receipt). Replace manual `build_receipt()` calls with "
            "`formalgen.certify_mechanism_with_evidence(mech_json, evidence_dict, numerical_tests=...)`."
        )
        advisories.append(msg)
        strict_failures.append(msg)

    if ev_summary["unlinked_evidence"]:
        msg = (
            f"FG-REC-004: {len(ev_summary['unlinked_evidence'])}/{ev_summary['files_scanned']} "
            "evidence receipts lack `metadata.mechanism_id` / `metadata.lean_lock_sha256` linkage. "
            "Use `formalgen.certify_mechanism_with_evidence(...)` to bind evidence to its Lean lock."
        )
        advisories.append(msg)
        strict_failures.append(msg)

    return {
        "directory": str(dir_path),
        "mechanism_count": len(mech_list),
        "chained_mechanism_count": len(chained_ids),
        "isolated_mechanism_count": len(isolated_ids),
        "isolated_mechanisms": isolated_ids,
        "certified_chain_count": chains_info["total_certified_chains"],
        "chains_by_length": chains_info["chains_by_length"],
        "sample_chains": chains_info["sample_chains"][:10],
        "compositional_benchmark": bench,
        "near_misses": near_misses[:max_near_misses],
        "provenance_counts": prov_counts,
        "evidence_custody": ev_summary,
        "advisories": advisories,
        "strict_failures": strict_failures,
        "strict_passed": len(strict_failures) == 0,
    }
