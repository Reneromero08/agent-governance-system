"""Compositional health & evidence-custody diagnostics for FormalGen theory directories.

Implements Lauren Tan's diagnostic guardrail philosophy for scientific FormalGen
payloads: instead of silently letting a frontier directory accumulate isolated
mechanism islands, unchained evidence receipts, or zero-assumption provenance
inflation, this module emits concrete, actionable diagnostics naming the exact
wire, bound conflict, or receipt linkage fix.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Sequence

from .compositional_graph import CompositionalGraph
from .equations import record_obligations
from .lean_certifier import (
    certify_lean_source,
    certify_point,
    equation_lock_sha256,
    generate_mechanism_lean,
)
from .loader import (
    SKIP_DIR_NAMES,
    _as_float,
    _reject_duplicate_json_keys,
    _reject_json_constant,
    mechanism_from_text,
)
from .pipeline import (
    NumericalTestSpec, _load_receipt_module, evidence_receipt, registration_receipt,
    run_numerical_test, source_review,
)
from .schema import MechanismRecord, effective_verification_tier, sha256_record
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


def _read_local(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("expected a regular local file")
    return path.read_text(encoding="utf-8")


def evidence_owner(path: Path, root: Path, study_dirs: Collection[Path] | None = None) -> Path | None:
    """Find the nearest active study, using only the supplied snapshot when given."""
    if not path.is_relative_to(root) or not SKIP_DIR_NAMES.isdisjoint(path.relative_to(root).parts):
        return None
    for folder in path.parents:
        if study_dirs is None:
            if any(folder.glob("*.mechanism.json")):
                return folder
        elif folder in study_dirs:
            return folder
        if folder == root:
            break
    return None


def _check_seal(ef, data, read, *, study_dir: Path | None = None, verify_lean: bool = False,
                lean_cache: Dict[str, None] | None = None):
    """Replay the two v1 commitments, optionally re-verifying Lean live."""
    cert, receipt = data["formalgen_certification"], data["receipt"]
    if not isinstance(cert, dict) or not isinstance(receipt, dict):
        raise ValueError("expected a certification and a receipt")
    # The envelope is excluded from the payload hash. Only the fields
    # reconstructed or explicitly checked below are covered by the v1 seal.
    fields = {"mechanism_id", "mechanism_file", "accepted", "record_sha256", "lean_status",
              "lean_lock_sha256", "mechanism_receipt_hash", "upstream_receipt_hash", "numerical_results"}
    if cert.keys() != fields:
        raise ValueError(f"missing or unexpected certification fields: {sorted(fields ^ cert.keys())}")
    name = cert["mechanism_file"]
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".mechanism.json"):
        raise ValueError("invalid mechanism filename")
    path = (study_dir or ef.parent) / name
    try:
        text = read(path)
    except FileNotFoundError:
        if study_dir is not None or ef.parent.name != "results":
            raise
        path = ef.parent.parent / name
        text = read(path)
    mech = mechanism_from_text(text, path)
    review = source_review(mech)
    if not review.passed or cert["accepted"] is not True:
        raise ValueError("unaccepted mechanism or evidence")
    if cert["mechanism_id"] != mech.mechanism_id or cert["record_sha256"] != mech.sha256():
        raise ValueError("mechanism record mismatch")
    if cert["lean_status"] != "lean_kernel_verified":
        raise ValueError("receipt does not record live kernel verification")
    lean_code, skel_lock = generate_mechanism_lean(mech)
    proof = record_obligations(mech)
    if proof.evaluated_laws:
        point_source = proof.lean(mech.sha256())
        lock = equation_lock_sha256(point_source)
    else:
        point_source = None
        lock = skel_lock
    if cert["lean_lock_sha256"] != lock:
        raise ValueError("mechanism lock mismatch")
    if verify_lean:
        rec_sha = mech.sha256()
        if lean_cache is None or rec_sha not in lean_cache:
            skel_res = certify_lean_source(lean_code)
            if not skel_res.passed or skel_res.status != "lean_kernel_verified":
                raise ValueError(f"live Lean verification failed for {mech.mechanism_id}: {skel_res.status}")
            if point_source is not None:
                pt_res = certify_point(
                    point_source, timeout_seconds=180 if proof.observations else 30
                )
                if not pt_res.passed or pt_res.status != "lean_kernel_verified":
                    raise ValueError(
                        f"live Lean equation witness failed for {mech.mechanism_id}: {pt_res.status}"
                    )
            elif effective_verification_tier(mech) != "draft":
                raise ValueError(
                    f"live Lean equation witness missing for verified mechanism {mech.mechanism_id}"
                )
            if lean_cache is not None:
                lean_cache[rec_sha] = None
    clean = {k: v for k, v in data.items() if k not in ("receipt", "formalgen_certification")}
    payload_sha = sha256_record(clean)
    if receipt["post_sha256"] != payload_sha:
        raise ValueError("evidence payload digest mismatch")
    results = cert["numerical_results"]
    if not isinstance(results, list):
        raise ValueError("invalid numerical_results")
    for r in results:
        if not isinstance(r, dict) or any(type(r[k]) not in (int, float)
                                         for k in ("predicted", "actual", "rel_tol")):
            raise ValueError("invalid numerical result")
        recomputed = run_numerical_test(NumericalTestSpec(
            r["test_id"], r["description"], lambda: r["actual"], r["predicted"], r["rel_tol"]
        ))
        if not recomputed["passed"] or sha256_record(recomputed) != sha256_record(r):
            raise ValueError("numerical result mismatch")
    parent = cert["upstream_receipt_hash"]
    if not isinstance(parent, str) or (parent and not re.fullmatch("[0-9a-fA-F]{64}", parent)):
        raise ValueError("invalid upstream receipt hash")
    lean = {"status": cert["lean_status"], "lock_sha256": lock}
    registration = registration_receipt(mech, review, lean, results, parent or None)
    digest = registration["receipt_hash"]
    if cert["mechanism_receipt_hash"] != digest or receipt["parent_receipt_hash"] != digest:
        raise ValueError("registration or upstream commitment mismatch")
    expected = evidence_receipt(mech, path, payload_sha, digest, lean, results, receipt["operation"])
    if sha256_record(receipt) != sha256_record(expected):
        raise ValueError("evidence metadata or receipt mismatch")
    if mech.mechanism_id == "cat_cas_eh10_runtime_readout_decoupling" and ef.name == "evidence_eh10.json":
        ledger = entropy_stage_ledger(ef.parent, read=read)
        if clean.get("verified_stage1_to_4_receipt_ledger") != ledger or parent != ledger["EH-03"]["receipt_hash"]:
            raise ValueError("Stale EH-10 evidence ledger or upstream link")
    return receipt["receipt_hash"], parent, mech.mechanism_id, mech.sha256()


def _inspect_evidence(ef, read, summary, *, study_dir: Path | None = None, verify_lean: bool = False,
                      lean_cache: Dict[str, None] | None = None):
    """One validator for single files, Git blobs and directory audits."""
    errors = []

    def fail(code, key, message):
        errors.append(f"FG-REC-{code}: {ef.name}: {message}")
        summary[key].append(ef.name if code != "001" else f"{ef.name}: {message}")

    try:
        data = json.loads(read(ef), object_pairs_hook=_reject_duplicate_json_keys,
                          parse_float=lambda token: _as_float(Decimal(token), "evidence"),
                          parse_constant=_reject_json_constant)
        receipts = _extract_receipts(data)
        if not receipts:
            fail("002", "missing_receipt_files", "missing thought.catalytic_receipt.v1")
            return errors, None
        lab_rec = _load_receipt_module()
        valid_before = summary["valid_receipts"]
        for rpath, rcpt in receipts:
            errs = lab_rec.verify_receipt(rcpt)
            if errs:
                fail("001", "invalid_receipts", f"{rpath}: {errs}")
                continue
            summary["valid_receipts"] += 1
            # Nested receipts inside the evidence payload (e.g. root tape/holo/chat
            # custody receipts) must verify structurally, while FormalGen chaining
            # and Lean-lock linkage apply to the top-level envelope receipt.
            if rpath not in ("$", "receipt"):
                continue
            if not str(rcpt.get("parent_receipt_hash", "")).strip():
                fail("003", "unchained_receipts", f"{rpath}: empty parent_receipt_hash")
            meta = rcpt.get("metadata")
            if not isinstance(meta, dict) or not (meta.get("mechanism_id") and meta.get("lean_lock_sha256")):
                fail("004", "unlinked_evidence", f"{rpath}: missing mechanism or Lean lock")
        if not errors:
            if not isinstance(data, dict) or "formalgen_certification" not in data or "receipt" not in data:
                fail("004", "unlinked_evidence", "missing top-level FormalGen seal")
            else:
                try:
                    return errors, _check_seal(
                        ef, data, read, study_dir=study_dir, verify_lean=verify_lean, lean_cache=lean_cache
                    )
                except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
                    summary["valid_receipts"] = valid_before
                    raise
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError) as exc:
        fail("001", "invalid_receipts", str(exc))
    return errors, None


def _summary():
    return dict(files_scanned=0, valid_receipts=0, invalid_receipts=[], unchained_receipts=[],
                unlinked_evidence=[], missing_receipt_files=[], verified_seals=0,
                resolved_upstream=0, external_upstream=[])


def audit_evidence_file(evidence_path: Path, *, read=_read_local, verify_lean: bool = False,
                        study_dir: Path | None = None) -> List[str]:
    """Check the complete envelope against its mechanism, lock and registration."""
    return _inspect_evidence(Path(evidence_path), read, _summary(), study_dir=study_dir,
                             verify_lean=verify_lean)[0]


def entropy_stage_ledger(directory: Path, *, read=_read_local) -> dict:
    """Rebuild the EH-10 handoff from verified envelopes in the same snapshot."""
    files = [(f"EH-{i:02d}", f"evidence_eh{i:02d}.json", f"cat_cas_eh{i:02d}_") for i in range(1, 10)]
    files.insert(7, ("GROK-FG", "evidence_grok_screen.json", "cat_cas_grok_boundary_catalysis_screen"))
    ledger = {}
    for label, name, prefix in files:
        path = directory / name
        errors = audit_evidence_file(path, read=read)
        if errors:
            raise ValueError(f"Invalid {label} prerequisite: {errors}")
        evidence = json.loads(read(path))
        if not evidence["formalgen_certification"]["mechanism_id"].startswith(prefix):
            raise ValueError(f"Wrong mechanism for {label}")
        ledger[label] = {"verdict": evidence["verdict"], "receipt_hash": evidence["receipt"]["receipt_hash"]}
    return ledger


def audit_evidence_paths(evidence_files: Sequence[Path], *, read=_read_local,
                         records: Dict[str, str] | None = None,
                         owner_for: Callable[[Path], Path | None] | None = None,
                         verify_lean: bool = False) -> Dict[str, Any]:
    """Validate the whole tree, counting seals for the requested records separately."""
    ev_summary = _summary()
    ev_summary["files_scanned"] = len(evidence_files)
    seals = {}
    other = []
    available = set()
    lean_cache: Dict[str, None] = {}
    for ef in evidence_files:
        before = ev_summary["valid_receipts"]
        _, link = _inspect_evidence(
            ef, read, ev_summary, study_dir=owner_for(ef) if owner_for else None,
            verify_lean=verify_lean, lean_cache=lean_cache,
        )
        if link is not None:
            digest, parent, mid, record_hash = link
            available.add(digest)
            # Nested experiments can own their own pairs. Never skip inspecting
            # a file based on unverified metadata, or hide a broken nested seal.
            if records is not None and mid not in records:
                other.append(str(ef))
                ev_summary["valid_receipts"] = before
            elif records is not None and records[mid] != record_hash:
                ev_summary["invalid_receipts"].append(f"{ef.name}: different record for {mid}")
                ev_summary["valid_receipts"] = before
            else:
                seals[ef] = parent
    ev_summary["other_verified_seals"] = other
    ev_summary["verified_seals"] = len(seals)
    for ef, parent in seals.items():
        if parent:
            if parent in available:
                ev_summary["resolved_upstream"] += 1
            else:
                ev_summary["external_upstream"].append(str(ef))

    return ev_summary


def audit_theory_directory(
    directory: Path,
    mechanisms: Sequence[MechanismRecord],
    *,
    max_chain_length: int = 4,
    max_near_misses: int = 12,
    verify_lean: bool = False,
    exclude_dirs: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Audit compositional connectivity, provenance honesty, and evidence receipt chaining."""
    dir_path = Path(directory).resolve()
    mech_list = list(mechanisms)
    mech_by_id = {m.mechanism_id: m for m in mech_list}

    graph = CompositionalGraph(mech_list)
    bench = graph.benchmark_pruning()
    chains_info = graph.enumerate_certified_chains(max_length=max_chain_length, max_chains=200)

    chained_ids = set(chains_info["chained_mechanisms"])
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
    excluded = tuple(Path(d).resolve() for d in exclude_dirs)
    evidence_files = (
        sorted(
            p
            for p in dir_path.rglob("evidence_*.json")
            if p.is_file()
            and not (SKIP_DIR_NAMES & set(p.relative_to(dir_path).parts))
            and not any(p.resolve().is_relative_to(ex) for ex in excluded)
        )
        if dir_path.is_dir()
        else []
    )
    ev_summary = audit_evidence_paths(
        evidence_files,
        records={m.mechanism_id: m.sha256() for m in mech_list},
        owner_for=lambda path: evidence_owner(path, dir_path),
        verify_lean=verify_lean,
    )

    advisories: List[str] = []
    strict_failures: List[str] = []

    if ev_summary["external_upstream"]:
        advisories.append(
            f"FG-REC-005: {len(ev_summary['external_upstream'])} upstream link(s) "
            "could not be resolved in this directory."
        )

    if len(mech_list) >= 2 and chains_info["screened_chain_count"] == 0:
        msg = (
            f"FG-COMP-001: {len(mech_list)} mechanisms in `{dir_path.name}` form 0 screened "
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
        "screened_chain_count": chains_info["screened_chain_count"],
        "chain_scope": chains_info["chain_scope"],
        "chains_truncated": chains_info["truncated"],
        "chains_with_unresolved_conditions": chains_info["chains_with_unresolved_conditions"],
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
