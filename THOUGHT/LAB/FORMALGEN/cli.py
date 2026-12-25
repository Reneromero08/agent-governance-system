#!/usr/bin/env python3
"""FormalGen command-line interface for ``THOUGHT/LAB`` science payload.

Subcommands
-----------
``check``
    Register mechanisms through the full :class:`FormalGenPipeline`
    (source review + Lean 4 kernel certificate + canonical
    ``thought.catalytic_receipt.v1`` receipt) and fail closed on any rejection.

    * ``check [path ...]`` -- check exactly the listed ``*.mechanism.json`` files.
    * ``check --changed``  -- inspect ``git diff --cached --name-only``; exit 0
      immediately when no staged path touches the science surface, otherwise
      validate every staged mechanism file plus the built-in corpus (unless
      ``--skip-corpus``) and the 3-mechanism Savant custody chain.
    * ``check``            -- discover every ``*.mechanism.json`` below
      ``THOUGHT/LAB``, register the 12-mechanism corpus, run the Fig. 5
      compositional-graph pruning check and certify the Savant custody chain.

``graph``
    Fig. 5 pruning metrics plus screened chain candidates over the corpus and
    every discovered mechanism file (deduplicated by ``mechanism_id``). With
    --verify, reassemble and kernel-check every screened path.

``chain``
    Check an ordered path and report exact transfers and Lean proof scope.

``certify``
    Full pipeline certification for one mechanism (corpus id or file path),
    returning the Lean status, lock/record digests and canonical receipt.

The CLI is executable from any working directory; it puts the ``FORMALGEN``
directory on ``sys.path`` itself. Numerical screening uses SciPy/HiGHS.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, Tuple

FORMALGEN_DIR = Path(__file__).resolve().parent
LAB_ROOT = FORMALGEN_DIR.parent
_DEFAULT_REPO_ROOT = LAB_ROOT.parent.parent

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))

from corpus.lab_mechanisms import (  # noqa: E402  (path bootstrap must come first)
    BRIDGE_PAIRS,
    MECHANISM_IDS,
    NEGATIVE_CONTROLS,
    build_lab_mechanism_corpus,
    get_mechanism_by_id,
)
from formalgen.compass import _PINS, use_index_reader  # noqa: E402
from formalgen.compositional_graph import CompositionalGraph  # noqa: E402
from formalgen.diagnostics import (  # noqa: E402
    audit_evidence_file,
    audit_evidence_paths,
    audit_theory_directory,
    evidence_owner,
)
from formalgen.equations import record_obligations  # noqa: E402
from formalgen.lean_certifier import (  # noqa: E402
    default_lean_workers,
    find_lean_binary,
    generate_mechanism_lean,
    map_parallel,
)
from formalgen.loader import (  # noqa: E402
    SKIP_DIR_NAMES,
    _reject_duplicate_json_keys,
    discover_mechanism_files,
    mechanism_from_json,
    mechanism_from_text,
)
from formalgen.pipeline import FormalGenPipeline, precertify_mechanisms  # noqa: E402
from formalgen.schema import (  # noqa: E402
    MechanismRecord,
    effective_verification_tier,
    sha256_record,
)
from formalgen.typing_and_feasibility import canonical_wire_vocabulary  # noqa: E402

SAVANT_CUSTODY_CHAIN: Tuple[str, ...] = (
    "cat_cas_xor_tape",
    "holo_borrow_return",
    "cat_chat_bundle_attest",
)

SCIENCE_PREFIXES: Tuple[str, ...] = (
    "THOUGHT/LAB/FORMALGEN/",
    "THOUGHT/LAB/FORMULA/active/v2_3/",
)
SCIENCE_EXACT_FILES: Tuple[str, ...] = (
    "THOUGHT/LAB/_lib/receipt.py",
    "THOUGHT/LAB/EIGEN_HOLO/holo/weights/lib/holo_receipt.py",
)
MECHANISM_SUFFIX = ".mechanism.json"
COMPASS_ROOT = "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"
COMPASS_MANIFEST = "THOUGHT/LAB/FORMALGEN/formalgen/compass_pins.json"


def _compass_hashes(pins) -> Dict[str, str]:
    hashes = {}
    for rel, group in pins.items():
        proof = Path(COMPASS_ROOT) / rel
        hashes[proof.as_posix()] = group["lean_sha256"]
        for pin in group["models"].values():
            hashes[proof.with_name(pin["evidence"]).as_posix()] = pin["evidence_sha256"]
    return hashes


@cache
def _pinned_compass_paths() -> frozenset[str]:
    return frozenset(_compass_hashes(_PINS))


def _as_bytes(data: str | bytes) -> bytes:
    return data.encode("utf-8") if isinstance(data, str) else data


def _compass_dependents(root, files, read, changed, hashes):
    """Only a verified envelope can name additional inputs, of any file type."""
    for rel, digest in hashes.items():
        path = root / rel
        if path.suffix != ".json" or path not in files:
            continue
        raw = _as_bytes(read(path))
        if hashlib.sha256(raw).hexdigest() != digest:
            continue
        for name in json.loads(raw).get("compass_files_sha256", {}):
            dep = (Path(COMPASS_ROOT) / name).as_posix()
            if dep in changed:
                yield dep, path.parent


def _committed_compass_pins(root: Path) -> dict:
    """The worktree may already contain the proposed pins, including removals."""
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"HEAD:{COMPASS_MANIFEST}"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode == 1:  # New manifest or initial commit.
        return {}
    result.check_returncode()
    oid = result.stdout.strip()
    return json.loads(_read_blobs(root, [oid])[oid])


def _manifest_failures(
    root: Path, pins: dict, records: Dict[Tuple[Path, str], str], *,
    read_bytes=None, previous: Optional[dict] = None,
    checked_dirs: Optional[Collection[Path]] = None,
) -> Iterable[str]:
    """Check all active pins in full mode, even for studies with no records left."""
    label = "staged Compass" if checked_dirs is not None else "Compass"
    if checked_dirs is not None and previous is None:
        # An unchanged manifest only needs the studies affected by this commit.
        pins = {source: group for source, group in pins.items()
                if (root / COMPASS_ROOT / source).parent in checked_dirs}
    for rel, digest in _compass_hashes(pins).items():
        path = root / rel
        try:
            if read_bytes is None:
                if not path.is_relative_to(root / COMPASS_ROOT) or path.resolve() != path:
                    yield f"Unexpected Compass path: {rel}"
                    continue
                raw = path.read_bytes()
            else:
                raw = read_bytes(path)
        except OSError:
            yield f"Missing {label} artifact: {rel}"
            continue
        if hashlib.sha256(raw).hexdigest() != digest:
            yield f"Changed {label} artifact: {rel}"

    owners = set()
    for source, group in pins.items():
        folder = (root / COMPASS_ROOT / source).parent
        if not group["models"]:
            yield f"No models for {label} proof: {source}"
        for mid, pin in group["models"].items():
            if mid in owners:
                yield f"Duplicate {label} model: {mid}"
            owners.add(mid)
            if checked_dirs is not None and folder not in checked_dirs:
                continue
            key = (folder, mid)
            if key not in records or records[key] != pin["record_sha256"]:
                yield f"Missing or mismatched {label} record: {mid}"
    for source, group in (previous or {}).items():
        folder = (root / COMPASS_ROOT / source).parent
        for mid in group["models"]:
            if mid not in owners and (folder, mid) in records:
                yield f"Removed Compass pin for an existing staged record: {mid}"


GRAPH_MAX_LENGTH = 3
GRAPH_MAX_CHAINS = 2000
CHANGED_SKIP_MESSAGE = "[formalgen] SKIP (no staged science/mechanism changes)"


# --------------------------------------------------------------------------- #
# Environment helpers
# --------------------------------------------------------------------------- #
def repo_root() -> Path:
    """Best-effort repository root: ask git, else fall back to the path layout."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(LAB_ROOT), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return _DEFAULT_REPO_ROOT
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip()).resolve()
    return _DEFAULT_REPO_ROOT


def staged_paths(root: Path) -> List[str]:
    """Include removals and both sides of renames so old dependents are checked."""
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--cached", "--name-only", "--no-renames", "-z"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "git diff --cached failed: "
            + (proc.stderr.strip() or proc.stdout.strip() or f"exit={proc.returncode}")
        )
    return [name for name in proc.stdout.split("\0") if name]


def is_science_path(rel_path: str, *, pinned: Optional[Collection[str]] = None) -> bool:
    posix = rel_path.replace("\\", "/")
    if posix.endswith(MECHANISM_SUFFIX):
        return True
    if posix in SCIENCE_EXACT_FILES or posix in (pinned if pinned is not None else _pinned_compass_paths()):
        return True
    return any(posix == prefix.rstrip("/") or posix.startswith(prefix) for prefix in SCIENCE_PREFIXES)


def _read_blobs(root: Path, oids: Collection[str]) -> Dict[str, bytes]:
    """Fetch the requested object IDs in one Git process, preserving exact bytes."""
    if not oids:
        return {}
    result = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input="".join(oid + "\n" for oid in oids).encode("ascii"),
        capture_output=True, timeout=60, check=True,
    )
    stream = io.BytesIO(result.stdout)
    data = {}
    for oid in oids:
        name, kind, length = stream.readline().split()
        if name.decode("ascii") != oid or kind != b"blob":
            raise ValueError(f"Unexpected Git object for {oid}")
        data[oid] = stream.read(int(length))
        if stream.read(1) != b"\n":
            raise ValueError(f"Incomplete Git blob for {oid}")
    return data


def _index_snapshot(root: Path):
    """Snapshot Lab blob IDs, fetching content only when a check needs it."""
    if (root / "THOUGHT" / "LAB").is_dir():
        pathspecs = [
            ":(glob)THOUGHT/LAB/**/*.mechanism.json",
            ":(glob)THOUGHT/LAB/**/evidence_*.json",
            # Pinned evidence can name additional inputs, including binary .holo files.
            COMPASS_ROOT,
            COMPASS_MANIFEST,
        ]
    else:
        pathspecs = [":(glob)**/*.mechanism.json", ":(glob)**/evidence_*.json"]
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--stage", "-z", "--", *pathspecs],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
    )
    blobs = {}
    for row in proc.stdout.split("\0"):
        if not row:
            continue
        meta, name = row.split("\t", 1)
        mode, oid, stage = meta.split()
        if stage != "0" or not mode.startswith("100"):
            # Ignore unrelated non-regular files. Any pin referring to one
            # will fail as missing instead of following a working-tree link.
            if not (name == COMPASS_MANIFEST or name.endswith((MECHANISM_SUFFIX, ".lean"))
                    or Path(name).match("evidence_*.json")):
                continue
            raise ValueError(f"Expected regular staged file: {name}")
        blobs[root / name] = oid

    # Batch the two inventories independently. Unrelated changes need neither,
    # and binary attachments are still fetched on demand.
    manifest = root / COMPASS_MANIFEST

    @cache
    def mechanism_blobs():
        return _read_blobs(root, {blobs[p] for p in _indexed_lab_mechanisms(root, blobs)})

    @cache
    def pinned_blobs():
        hashes = _compass_hashes(json.loads(read(manifest)))
        return _read_blobs(root, {blobs[root / rel] for rel in hashes if root / rel in blobs})

    @cache
    def read(path):
        if path not in blobs:
            raise FileNotFoundError(f"Not in index: {path}")
        oid = blobs[path]
        data = None
        if path.name.endswith(MECHANISM_SUFFIX):
            data = mechanism_blobs().get(oid)
        elif manifest in blobs and path.is_relative_to(root / COMPASS_ROOT):
            data = pinned_blobs().get(oid)
        if data is None:
            data = _read_blobs(root, (oid,))[oid]
        # Preserve line endings for hash checks and leave binary dependencies intact.
        return data.decode("utf-8") if path.suffix in (".json", ".lean") else data

    return blobs, read


def _indexed_lab_mechanisms(root: Path, files: Collection[Path]) -> set[Path]:
    """Match full Lab discovery without consulting the working tree."""
    lab = root / "THOUGHT" / "LAB"
    return {p for p in files if p.name.endswith(MECHANISM_SUFFIX)
            and p.is_relative_to(lab) and SKIP_DIR_NAMES.isdisjoint(p.relative_to(lab).parts)}


def is_formalgen_backed_evidence(rel_path: str, root: Path, files=None, *, study_dirs=None) -> bool:
    """Include nested evidence and staged removals, without consulting local files for an index."""
    path = root / rel_path
    if not path.match("evidence_*.json") or (files is None and not path.is_file()):
        return False
    if files is not None and study_dirs is None:
        study_dirs = {p.parent for p in _indexed_lab_mechanisms(root, files)}
    return evidence_owner(path, root / "THOUGHT" / "LAB", study_dirs) is not None


def _indexed_lab_evidence(root: Path, files: Collection[Path]) -> List[Path]:
    dirs = {p.parent for p in _indexed_lab_mechanisms(root, files)}
    lab = root / "THOUGHT" / "LAB"
    return sorted(p for p in files if p.match("evidence_*.json") and evidence_owner(p, lab, dirs) is not None)


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def emit_json(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _relative(path: Path) -> str:
    for base in (LAB_ROOT, _DEFAULT_REPO_ROOT):
        try:
            return path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            continue
    return str(path)


def _registered_sha256(pipeline: FormalGenPipeline) -> Dict[str, str]:
    return {
        mech.mechanism_id: pipeline.acceptance_record(mech.mechanism_id).record_sha256
        for mech in pipeline.registered_mechanisms()
    }


_SCOPE_FIELDS = ("scope", "skeleton_status", "point_status", "point_sha256",
                 "equation_witness_verified", "numerical_status",
                 "evaluated_laws", "opaque_laws", "unresolved_conditions", "observations", "combined_assumptions")


def _register(
    pipeline: FormalGenPipeline,
    mech: MechanismRecord,
    parent_receipt_hash: Optional[str],
    *,
    require_equations: bool = False,
    precertified: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Register one mechanism, converting any pipeline error into a report row."""
    try:
        record = pipeline.register_mechanism(
            mech,
            parent_receipt_hash=parent_receipt_hash,
            require_equations=require_equations,
            _precertified=precertified,
        )
    except (KeyError, ValueError) as exc:
        return {
            "mechanism_id": mech.mechanism_id,
            "registered": False,
            "accepted": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    receipt = record.canonical_receipt
    return {
        "mechanism_id": mech.mechanism_id,
        "registered": True,
        "accepted": bool(record.accepted),
        "verification_tier": effective_verification_tier(mech),
        "record_sha256": record.record_sha256,
        "source_review_passed": bool(record.source_review.passed),
        "source_review_issues": list(record.source_review.issues),
        **{key: record.lean_certification.get(key) for key in _SCOPE_FIELDS},
        "lean_status": record.lean_certification["status"],
        "lean_kernel_verified": record.lean_certification["status"] == "lean_kernel_verified",
        "lean_lock_sha256": record.lean_certification["lock_sha256"],
        "receipt_hash": receipt["receipt_hash"],
        "receipt_errors": list(pipeline.receipt_module.verify_receipt(receipt)),
    }


def _failure_rows(rows: Iterable[Dict[str, Any]]) -> List[str]:
    failures: List[str] = []
    for row in rows:
        if row.get("accepted"):
            continue
        label = row.get("mechanism_id") or row.get("path") or "<unknown>"
        detail: List[str] = []
        if row.get("error"):
            detail.append(str(row["error"]))
        if row.get("source_review_issues"):
            detail.append("source_review=" + "; ".join(row["source_review_issues"]))
        if row.get("receipt_errors"):
            detail.append("receipt=" + "; ".join(row["receipt_errors"]))
        if row.get("lean_status") and not row.get("lean_kernel_verified"):
            detail.append(f"lean_status={row['lean_status']}")
        failures.append(f"{label}: " + (" | ".join(detail) if detail else "rejected"))
    return failures


def _chain_row(pipeline: FormalGenPipeline) -> Dict[str, Any]:
    chain = pipeline.certify_chain(SAVANT_CUSTODY_CHAIN)
    receipt = chain.get("canonical_receipt") or {}
    lean = chain.get("lean") or {}
    return {
        "chain": list(SAVANT_CUSTODY_CHAIN),
        "scope": chain.get("scope"),
        "bound_certificate_sha256": chain.get("bound_certificate_sha256"),
        "equation_witness_verified": bool(chain.get("equation_witness_verified")),
        "certified": bool(chain.get("certified")),
        "reason": chain.get("reason"),
        "chain_certificate_sha256": chain.get("chain_certificate_sha256"),
        "lean_status": lean.get("status"),
        "lean_kernel_verified": lean.get("status") == "lean_kernel_verified",
        "receipt_hash": receipt.get("receipt_hash"),
        "receipt_errors": list(chain.get("receipt_errors") or []),
    }


def _verify_graph(
    mechanisms: Sequence[MechanismRecord], chains: Dict[str, Any], require_equations: bool,
    *, workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Check all screened paths in one registry, independently of the display sample."""
    pipeline = FormalGenPipeline()
    precertified = precertify_mechanisms(mechanisms, workers=workers)
    registrations = [_register(pipeline, mech, None, precertified=precertified) for mech in mechanisms]
    failures = _failure_rows(registrations)
    for row in registrations:
        if row["accepted"] and not row["lean_kernel_verified"]:
            failures.append(f"{row['mechanism_id']}: live Lean verification required")
    if chains["truncated"]:
        failures.append("Chain enumeration was truncated")
    paths = chains["screened_paths"]
    if not paths or len(paths) != chains["screened_chain_count"]:
        failures.append("Expected a nonempty path list covering every screened chain")

    rows = []
    witnesses = {}
    affected = Counter()
    only_gap = Counter()
    scopes = Counter()
    chain_results = pipeline.certify_chains_parallel(
        [path["mechanisms"] for path in paths],
        require_equations=False,
        workers=workers,
    )
    for path, result in zip(paths, chain_results):
        chain_id = result["chain_id"]
        digest = result.get("bound_certificate_sha256")
        reason = result["reason"]
        if result["certified"] and digest != path["bound_certificate_sha256"]:
            reason = "witness changed between screening and verification"
        if chain_id in witnesses:
            reason = "duplicate chain identifier"
        verified = result["certified"] and reason is None
        steps = result.get("opaque_steps", [])
        if verified:
            witnesses[chain_id] = digest
            scopes[result["scope"]] += 1
            gaps = {tuple(step) for step in steps}
            affected.update(gaps)
            if len(gaps) == 1:
                only_gap.update(gaps)
        else:
            failures.append(f"{chain_id}: {reason}")
        rows.append({
            "chain_id": chain_id, "mechanisms": path["mechanisms"],
            "certified": verified, "reason": reason, "scope": result.get("scope"),
            "equation_witness_verified": verified and result["equation_witness_verified"],
            "bound_certificate_sha256": digest,
            "lean_status": (result["lean"] or {}).get("status"),
            "point_status": (result.get("point") or {}).get("status"),
            "receipt_hash": (result["canonical_receipt"] or {}).get("receipt_hash"),
            "receipt_errors": result["receipt_errors"],
            "opaque_steps": steps,
            "combined_assumptions": (result["chain_proof"] or {}).get("combined_assumptions", []),
            "interface_steps": (result["chain_proof"] or {}).get("interface_steps", []),
            "observations": (result["chain_proof"] or {}).get("observations", []),
            "computed_output": result.get("computed_output") if verified else None,
            "unresolved_conditions": result.get("unresolved_conditions", []),
        })
    if require_equations and not all(row["equation_witness_verified"] for row in rows):
        failures.append("Every screened chain must have a verified equation witness")
    return {
        "passed": not failures, "failures": failures, "require_equations": require_equations,
        "record_set_sha256": sha256_record({m.mechanism_id: m.sha256() for m in mechanisms}),
        "verified_witnesses_sha256": sha256_record(witnesses),
        "checked": len(rows), "certified": len(witnesses), "failed": len(rows) - len(witnesses),
        "equation_witness": scopes["equation_witness"],
        "interface_witness": scopes["interface_witness"],
        "sealed_table_chains": sum(row["certified"] and any(
            obs["method"] == "sealed_table" for obs in row["observations"]) for row in rows),
        "opaque_steps": [
            {"mechanism_id": mid, "morphism_id": law, "affected_chains": affected[mid, law],
             "only_gap_chains": only_gap[mid, law]}
            for mid, law in sorted(affected, key=lambda k: (-only_gap[k], -affected[k], k))
        ],
        "chains": rows,
    }


def _reference_controls(
    graph: CompositionalGraph, chains: Dict[str, Any], verification: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure declared controls separately from retention on unlabeled pairs."""
    pairs = {tuple(row["mechanisms"]) for row in chains["screened_paths"]}
    proved = {tuple(row["mechanisms"]) for row in verification["chains"]
              if row["certified"] and row["equation_witness_verified"]} if verification else set()
    positives = [
        {"mechanisms": list(pair), "screened": pair in pairs,
         "equation_verified": pair in proved if verification else None}
        for pair in BRIDGE_PAIRS
    ]
    negatives = []
    for mid, donor, trap, expected in NEGATIVE_CONTROLS:
        try:
            edge = graph.probe_interface(mid, donor, trap)
        except KeyError:
            observed = "missing_object"
        else:
            if edge.is_compositional:
                observed = "accepted"
            elif not edge.label_matches:
                observed = "missing_label_collision"
            elif not edge.typed_matches:
                observed = "typing"
            else:
                observed = edge.feasibility_reason
        negatives.append({"mechanism_id": mid, "donor": donor, "trap": trap,
                          "expected": expected, "observed": observed, "passed": observed == expected})
    return {
        "truncated": chains["truncated"],
        "positive_controls": positives, "negative_controls": negatives,
        "expected": len(positives), "matched": sum(row["screened"] for row in positives),
        "equation_verified": sum(row["equation_verified"] for row in positives) if verification else None,
        "expected_rejections": len(negatives), "correct_rejections": sum(row["passed"] for row in negatives),
        "false_positives": sum(row["observed"] == "accepted" for row in negatives),
    }


def _graph_payload(
    mechanisms: Sequence[MechanismRecord], *, verify: bool = False,
    require_equations: bool = False, all_lengths: bool = False,
    max_chains: Optional[int] = None, workers: Optional[int] = None,
) -> Dict[str, Any]:
    limit = GRAPH_MAX_CHAINS if max_chains is None else max_chains
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"max_chains must be a positive integer, got {limit!r}")
    graph = CompositionalGraph(mechanisms)
    benchmark = graph.benchmark_pruning()
    verify = verify or require_equations
    has_controls = set(MECHANISM_IDS).issubset(m.mechanism_id for m in mechanisms)
    chains = graph.enumerate_certified_chains(
        max_length=max(2, len(mechanisms)) if all_lengths else GRAPH_MAX_LENGTH,
        max_chains=limit, include_paths=verify or has_controls,
    )
    payload = {
        "mechanisms": [mech.mechanism_id for mech in mechanisms],
        "mechanism_count": len(mechanisms),
        "benchmark": benchmark,
        "chains_by_length": {k: n for k, n in chains["chains_by_length"].items() if n or not all_lengths},
        "total_certified_chains": chains["total_certified_chains"],
        "chain_scope": chains["chain_scope"],
        "screened_chain_count": chains["screened_chain_count"],
        "chains_with_unresolved_conditions": chains["chains_with_unresolved_conditions"],
        "compositional_boundary_edges": chains["compositional_boundary_edges"],
        "rejected_chain_count": chains["rejected_chain_count"],
        "rejected_samples": chains["rejected_samples"],
        "truncated": chains["truncated"],
        "max_length": chains["max_length"],
        "sample_chains": list(chains["sample_chains"]),
    }
    if verify:
        payload["verification"] = _verify_graph(mechanisms, chains, require_equations, workers=workers)
    if has_controls:
        benchmark["reference_controls"] = _reference_controls(graph, chains, payload.get("verification"))
    return payload


def _collect_mechanisms() -> Tuple[List[MechanismRecord], List[Dict[str, str]], List[str]]:
    """Corpus + every discovered mechanism file, deduplicated by mechanism_id."""
    ordered: Dict[str, MechanismRecord] = {}
    for mech in build_lab_mechanism_corpus():
        ordered.setdefault(mech.mechanism_id, mech)

    discovered: List[Dict[str, str]] = []
    failures: List[str] = []
    for path in discover_mechanism_files(LAB_ROOT):
        try:
            mech = mechanism_from_json(path)
        except ValueError as exc:
            failures.append(f"{_relative(path)}: {exc}")
            discovered.append({"path": _relative(path), "loaded": "false"})
            continue
        row = {
            "path": _relative(path),
            "mechanism_id": mech.mechanism_id,
            "record_sha256": mech.sha256(),
        }
        if mech.mechanism_id in ordered:
            if ordered[mech.mechanism_id].sha256() != mech.sha256():
                failures.append(f"{_relative(path)}: conflicting records for {mech.mechanism_id}")
            else:
                row["deduplicated"] = "true"
        else:
            ordered[mech.mechanism_id] = mech
        discovered.append(row)
    return list(ordered.values()), discovered, failures


# --------------------------------------------------------------------------- #
# check: explicit mechanism files
# --------------------------------------------------------------------------- #
def _check_paths(paths: Sequence[str], *, workers: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    pipeline = FormalGenPipeline()
    rows: List[Dict[str, Any]] = []
    parent: Optional[str] = None
    loaded: List[Tuple[str, Optional[MechanismRecord], Optional[str]]] = []

    for raw in paths:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.is_file():
            loaded.append((str(path), None, "file does not exist"))
            continue
        try:
            mech = mechanism_from_json(path)
        except ValueError as exc:
            loaded.append((str(path), None, str(exc)))
            continue
        loaded.append((str(path), mech, None))

    precertified = precertify_mechanisms(
        [mech for _, mech, _ in loaded if mech is not None], workers=workers
    )
    for path_str, mech, err in loaded:
        if mech is None:
            rows.append({"path": path_str, "loaded": False, "accepted": False, "error": err})
            continue
        row = _register(pipeline, mech, parent, precertified=precertified)
        row["path"] = path_str
        row["loaded"] = True
        if row.get("receipt_hash"):
            parent = row["receipt_hash"]
        rows.append(row)

    failures = _failure_rows(rows)
    passed = not failures
    return (
        0 if passed else 1,
        {
            "command": "check",
            "mode": "paths",
            "passed": passed,
            "lean_binary": find_lean_binary(),
            "checked_files": rows,
            "failures": failures,
        },
    )


# --------------------------------------------------------------------------- #
# check: changed-mode and full mode share one validators block
# --------------------------------------------------------------------------- #
def _validate_staged_mechanisms(
    pipeline: FormalGenPipeline, staged: Sequence[str], root: Path, read,
    files: Optional[Collection[Path]] = None, *, workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = _registered_sha256(pipeline)
    parent: Optional[str] = None

    # Index unchanged definitions first. Keep their canonical hashes separate
    # from verified records so an identical staged copy still gets checked.
    selected = [root / rel for rel in staged if rel.endswith(MECHANISM_SUFFIX)]
    active = _indexed_lab_mechanisms(root, files) if files is not None and selected else set()
    unchanged = set() if active.isdisjoint(selected) else active.difference(selected)
    peers: Dict[str, Dict[str, str]] = {}
    parsed_selected: List[Tuple[str, Path, Optional[MechanismRecord], Optional[str]]] = []
    for path in [*sorted(unchanged), *selected]:
        rel = path.relative_to(root).as_posix()
        try:
            mech = mechanism_from_text(read(path), path)
        except (ValueError, OSError) as exc:
            if path in unchanged:
                rows.append({"path": rel, "loaded": False, "accepted": False, "error": str(exc)})
            else:
                parsed_selected.append((rel, path, None, str(exc)))
            continue
        mid, digest = mech.mechanism_id, mech.sha256()
        if path in unchanged:
            peers.setdefault(mid, {})[digest] = rel
            continue
        parsed_selected.append((rel, path, mech, None))

    to_precertify: List[MechanismRecord] = []
    sim_seen = dict(seen)
    for rel, path, mech, err in parsed_selected:
        if mech is None:
            continue
        mid, digest = mech.mechanism_id, mech.sha256()
        others = peers.get(mid, {}) if path in active else {}
        if any(sha != digest for sha in others):
            continue
        if mid in sim_seen:
            continue
        sim_seen[mid] = digest
        to_precertify.append(mech)
    precertified = precertify_mechanisms(to_precertify, workers=workers)

    for rel, path, mech, err in parsed_selected:
        if mech is None:
            rows.append({"path": rel, "loaded": False, "accepted": False, "error": err})
            continue
        mid, digest = mech.mechanism_id, mech.sha256()
        identity = {"path": rel, "loaded": True, "mechanism_id": mid, "record_sha256": digest}
        others = peers.get(mid, {}) if path in active else {}
        conflict = next((name for sha, name in others.items() if sha != digest), None)
        if conflict is not None:
            rows.append({**identity, "accepted": False,
                         "error": f"conflicting records for {mid}: {rel} and {conflict}"})
            continue
        if mid in seen:
            if seen[mid] == digest:
                rows.append({**identity, "accepted": True, "deduplicated": True})
            else:
                rows.append({
                    **identity, "accepted": False,
                    "error": f"mechanism_id {mid!r} collides with a registered mechanism carrying different content",
                })
            continue
        row = _register(pipeline, mech, parent, precertified=precertified)
        row["path"] = rel
        row["loaded"] = True
        if row.get("receipt_hash"):
            parent = row["receipt_hash"]
        seen[mid] = digest
        rows.append(row)
    return rows


def _register_corpus(
    pipeline: FormalGenPipeline, parent: Optional[str], *, workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = _registered_sha256(pipeline)
    corpus = build_lab_mechanism_corpus()
    precertified = precertify_mechanisms(
        [mech for mech in corpus if mech.mechanism_id not in seen], workers=workers
    )
    for mech in corpus:
        if mech.mechanism_id in seen:
            if seen[mech.mechanism_id] == mech.sha256():
                rows.append(
                    {
                        "mechanism_id": mech.mechanism_id,
                        "registered": True,
                        "accepted": True,
                        "deduplicated": True,
                        "record_sha256": seen[mech.mechanism_id],
                    }
                )
            else:
                rows.append(
                    {
                        "mechanism_id": mech.mechanism_id,
                        "registered": True,
                        "accepted": False,
                        "record_sha256": seen[mech.mechanism_id],
                        "error": (
                            f"mechanism_id {mech.mechanism_id!r} was already registered with "
                            "different content; the corpus record cannot be shadowed"
                        ),
                    }
                )
            continue
        row = _register(pipeline, mech, parent, precertified=precertified)
        if row.get("receipt_hash"):
            parent = row["receipt_hash"]
        rows.append(row)
    return rows


def _check_changed(skip_corpus: bool, *, workers: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    root = repo_root()
    staged = staged_paths(root)
    files = None
    read = lambda path: path.read_text(encoding="utf-8")
    candidates = [rel for rel in staged if Path(rel).match("evidence_*.json")]
    records = [rel for rel in staged if rel.endswith(MECHANISM_SUFFIX)]
    compass_inputs = {rel for rel in staged if rel.startswith(COMPASS_ROOT)}
    pins = None
    previous = None
    pinned_dirs = set()
    if (candidates or records or compass_inputs or COMPASS_MANIFEST in staged) and (root / ".git").exists():
        files, read = _index_snapshot(root)
        if root / COMPASS_MANIFEST in files:
            pins = json.loads(read(root / COMPASS_MANIFEST), object_pairs_hook=_reject_duplicate_json_keys)
            if COMPASS_MANIFEST in staged:
                previous = _committed_compass_pins(root)
    hashes = _compass_hashes(_PINS if pins is None else pins)
    relevant = [rel for rel in staged if is_science_path(rel, pinned=hashes)]
    changed_dirs = {(root / rel).parent for rel in records}
    study_dirs = None
    if files is not None:
        # Keep a removed study as a boundary while checking for orphaned seals.
        study_dirs = {p.parent for p in _indexed_lab_mechanisms(root, files)} | changed_dirs

    def owner_for(path: Path) -> Optional[Path]:
        return evidence_owner(path, root / "THOUGHT" / "LAB", study_dirs)

    staged_evidence = [rel for rel in candidates
                       if is_formalgen_backed_evidence(rel, root, files, study_dirs=study_dirs)]
    # A changed pin or input can invalidate unchanged Compass records.
    affected = {rel for rel in staged_evidence if files is None or root / rel in files}
    if files is not None:
        pinned_dirs = {(root / rel).parent for rel in staged if rel in hashes}
        if pins is not None:
            for source in (previous or {}).keys() | pins.keys():
                folder = (root / COMPASS_ROOT / source).parent
                if folder in changed_dirs or (previous is not None and previous.get(source) != pins.get(source)):
                    pinned_dirs.add(folder)
        if compass_inputs:
            for rel, owner in _compass_dependents(root, files, read, compass_inputs, hashes):
                pinned_dirs.add(owner)
                if rel not in relevant:
                    relevant.append(rel)
        changed_dirs.update(pinned_dirs)
        # EH-10 commits to all previous stage seals, including the Grok screen.
        for rel in staged_evidence:
            ledger = (root / rel).with_name("evidence_eh10.json")
            if ledger in files:
                affected.add(ledger.relative_to(root).as_posix())
        for path in files:
            if path.parent in pinned_dirs and path.name.endswith(MECHANISM_SUFFIX):
                rel = path.relative_to(root).as_posix()
                if rel not in records:
                    records.append(rel)
            if changed_dirs and path.match("evidence_*.json") and owner_for(path) in changed_dirs:
                affected.add(path.relative_to(root).as_posix())

    payload: Dict[str, Any] = {
        "command": "check",
        "mode": "changed",
        "repo_root": str(root),
        "staged_file_count": len(staged),
        "relevant_paths": relevant,
        "staged_evidence_paths": staged_evidence,
        "lean_binary": find_lean_binary(),
        "passed": True,
        "failures": [],
    }

    if not relevant and not staged_evidence:
        payload["skipped"] = True
        payload["message"] = CHANGED_SKIP_MESSAGE
        return 0, payload

    pipeline = FormalGenPipeline()
    failures: List[str] = []

    def index_bytes_reader(path: Path) -> bytes:
        # Absence from the index is authoritative even if a local copy exists.
        if path not in files:
            raise FileNotFoundError(path)
        return _as_bytes(read(path))

    remaining = [rel for rel in records if files is None or root / rel in files]
    with use_index_reader(index_bytes_reader if files is not None else None, pins=pins):
        staged_rows = _validate_staged_mechanisms(pipeline, remaining, root, read, files, workers=workers)
        payload["staged_mechanisms"] = staged_rows
        failures.extend(_failure_rows(staged_rows))
        if pins is None and (COMPASS_MANIFEST in staged or pinned_dirs):
            failures.append(f"Missing staged Compass manifest: {COMPASS_MANIFEST}")
        elif pins is not None and (previous is not None or pinned_dirs):
            staged_hashes = {((root / row["path"]).parent, row["mechanism_id"]): row["record_sha256"]
                             for row in staged_rows if row.get("record_sha256")}
            failures.extend(_manifest_failures(
                root, pins, staged_hashes, read_bytes=index_bytes_reader,
                previous=previous, checked_dirs=pinned_dirs,
            ))

        # An unchanged child in another study can lose its only verified parent.
        # Resolve all active links against this index, including after deletions.
        unresolved = set()
        if files is not None and (records or staged_evidence):
            custody = audit_evidence_paths(_indexed_lab_evidence(root, files), read=read, owner_for=owner_for)
            payload["evidence_custody"] = custody
            unresolved = {Path(p).relative_to(root).as_posix() for p in custody["external_upstream"]}

        targets = sorted(affected | unresolved)
        checked_evidence = map_parallel(
            lambda rel: (
                rel,
                audit_evidence_file(root / rel, read=read, study_dir=owner_for(root / rel),
                                    verify_lean=(rel in affected)),
            ),
            targets,
            workers=workers,
        )
        evidence_rows: List[Dict[str, Any]] = []
        for rel, ev_errs in checked_evidence:
            if rel in unresolved:
                ev_errs.append(f"FG-REC-005: {rel}: unresolved upstream receipt in Git index")
            evidence_rows.append({"path": rel, "passed": not ev_errs, "errors": ev_errs})
            failures.extend(ev_errs)
    payload["staged_evidence"] = evidence_rows

    if skip_corpus:
        payload["corpus_skipped"] = True
        payload["savant_chain_skipped"] = True
    else:
        corpus_rows = _register_corpus(pipeline, None, workers=workers)
        payload["corpus"] = {
            "registered": len(corpus_rows),
            "accepted": sum(1 for row in corpus_rows if row.get("accepted")),
            "mechanisms": corpus_rows,
        }
        failures.extend(_failure_rows(corpus_rows))

        chain = _chain_row(pipeline)
        payload["savant_chain"] = chain
        if not chain["certified"]:
            failures.append(f"savant custody chain failed: {chain['reason']}")

    payload["failures"] = failures
    payload["passed"] = not failures
    return (0 if payload["passed"] else 1), payload


def _check_full(skip_corpus: bool, *, workers: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    pipeline = FormalGenPipeline()
    failures: List[str] = []
    payload: Dict[str, Any] = {
        "command": "check",
        "mode": "full" if not skip_corpus else "full_skip_corpus",
        "lean_binary": find_lean_binary(),
        "corpus_skipped": bool(skip_corpus),
    }

    corpus_rows: List[Dict[str, Any]] = []
    if skip_corpus:
        payload["corpus"] = {"registered": 0, "accepted": 0, "mechanisms": []}
    else:
        corpus_rows = _register_corpus(pipeline, None, workers=workers)
        payload["corpus"] = {
            "registered": len(corpus_rows),
            "accepted": sum(1 for row in corpus_rows if row.get("accepted")),
            "mechanisms": corpus_rows,
        }
        failures.extend(_failure_rows(corpus_rows))

    discovered_rows: List[Dict[str, Any]] = []
    discovered_by_dir: Dict[Path, List[MechanismRecord]] = {}
    seen = _registered_sha256(pipeline)
    parent: Optional[str] = None
    parsed_discovered: List[Tuple[Path, Optional[MechanismRecord], Optional[str]]] = []
    for path in discover_mechanism_files(LAB_ROOT):
        try:
            mech = mechanism_from_json(path)
        except ValueError as exc:
            parsed_discovered.append((path, None, str(exc)))
            continue
        parsed_discovered.append((path, mech, None))

    to_precertify: List[MechanismRecord] = []
    sim_seen = dict(seen)
    for _, mech, _ in parsed_discovered:
        if mech is None or mech.mechanism_id in sim_seen:
            continue
        sim_seen[mech.mechanism_id] = mech.sha256()
        to_precertify.append(mech)
    precertified = precertify_mechanisms(to_precertify, workers=workers)

    for path, mech, err in parsed_discovered:
        row: Dict[str, Any] = {"path": _relative(path)}
        if mech is None:
            row.update({"loaded": False, "accepted": False, "error": err})
            discovered_rows.append(row)
            failures.append(f"{row['path']}: {err}")
            continue
        row.update({"loaded": True, "mechanism_id": mech.mechanism_id})
        if mech.mechanism_id in seen:
            row["record_sha256"] = seen[mech.mechanism_id]
            if seen[mech.mechanism_id] == mech.sha256():
                row.update({"accepted": True, "deduplicated": True})
                discovered_by_dir.setdefault(path.parent, []).append(mech)
            else:
                row.update(
                    {
                        "accepted": False,
                        "error": (
                            f"mechanism_id {mech.mechanism_id!r} collides with a registered "
                            "mechanism carrying different content"
                        ),
                    }
                )
                failures.append(f"{row['path']}: {row['error']}")
            discovered_rows.append(row)
            continue
        registered = _register(pipeline, mech, parent, precertified=precertified)
        row.update(registered)
        row["path"] = _relative(path)
        seen[mech.mechanism_id] = mech.sha256()
        discovered_by_dir.setdefault(path.parent, []).append(mech)
        if registered.get("receipt_hash"):
            parent = registered["receipt_hash"]
        discovered_rows.append(row)

    payload["discovered"] = discovered_rows
    payload["discovered_accepted"] = sum(1 for row in discovered_rows if row.get("accepted"))
    failures.extend(_failure_rows(discovered_rows))
    discovered_hashes = {(folder, mech.mechanism_id): mech.sha256()
                         for folder, mechs in discovered_by_dir.items() for mech in mechs}
    failures.extend(_manifest_failures(_DEFAULT_REPO_ROOT, _PINS, discovered_hashes))

    # Resolve upstream links across sibling studies, including single-record
    # directories. Individual directory audits only see their local subtree.
    owners = {path: directory for directory in discovered_by_dir
              for path in directory.rglob("evidence_*.json")
              if path.is_file() and evidence_owner(path, directory, discovered_by_dir) == directory}
    custody = audit_evidence_paths(sorted(owners), owner_for=owners.__getitem__)
    payload["evidence_custody"] = custody
    if custody["external_upstream"]:
        failures.append(f"Unresolved upstream links in Lab evidence: {custody['external_upstream']}")
    dir_audits: List[Dict[str, Any]] = []
    all_dirs = sorted(discovered_by_dir.keys())
    for dpath in all_dirs:
        dmechs = discovered_by_dir[dpath]
        child_dirs = [sub for sub in all_dirs if sub != dpath and sub.is_relative_to(dpath)]
        audit = audit_theory_directory(dpath, dmechs, exclude_dirs=child_dirs)
        dir_audits.append(audit)
        failures.extend(f"{_relative(dpath)}: {issue}" for issue in audit["strict_failures"]
                        if issue.startswith("FG-REC-"))
    payload["directory_audits"] = dir_audits

    mechanisms = list(pipeline.registered_mechanisms())
    payload["graph"] = _graph_payload(mechanisms)

    if skip_corpus:
        payload["savant_chain"] = {"skipped": True}
    else:
        chain = _chain_row(pipeline)
        payload["savant_chain"] = chain
        if not chain["certified"]:
            failures.append(f"savant custody chain failed: {chain['reason']}")

    payload["failures"] = failures
    payload["passed"] = not failures
    return (0 if payload["passed"] else 1), payload


# --------------------------------------------------------------------------- #
# Command implementations
# --------------------------------------------------------------------------- #
def run_check(
    paths: Sequence[str], changed: bool, skip_corpus: bool, *, require_equations: bool = False,
    workers: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    default_lean_workers(workers)
    if paths:
        code, payload = _check_paths(paths, workers=workers)
    elif changed:
        code, payload = _check_changed(skip_corpus, workers=workers)
    else:
        code, payload = _check_full(skip_corpus, workers=workers)
    if payload.get("skipped"):
        return code, payload

    rows = [*payload.get("corpus", {}).get("mechanisms", []), *payload.get("discovered", []),
            *payload.get("staged_mechanisms", []), *payload.get("checked_files", [])]
    records = [row for row in rows if not row.get("deduplicated")]
    drafts = [r for r in records if r.get("verification_tier") == "draft"]
    verified_records = [r for r in records if r.get("verification_tier") != "draft"]
    gaps = [r for r in verified_records if not (r.get("accepted") and r.get("lean_kernel_verified")
            and r.get("point_status") == "lean_kernel_verified" and r.get("scope") == "equation_witness")]
    eq_report: Dict[str, Any] = {
        "required": require_equations,
        "checked": len(verified_records),
        "verified": len(verified_records) - len(gaps),
        "gaps": [r.get("mechanism_id") or r.get("path") for r in gaps],
    }
    if drafts:
        eq_report["drafts"] = [r.get("mechanism_id") or r.get("path") for r in drafts]
    payload["record_equations"] = eq_report
    if require_equations:
        if not records:
            payload["failures"].append("No records available for equation verification")
        for row in gaps:
            if row.get("accepted"):
                payload["failures"].append(
                    f"{row['mechanism_id']}: verified equation witness required for every recorded law "
                    f"(scope={row.get('scope')}, opaque={row.get('opaque_laws')})")
        if gaps or not records:
            payload["passed"] = False
            code = 1
    return code, payload


def run_graph(
    *, verify: bool = False, require_equations: bool = False, all_lengths: bool = False,
    max_chains: Optional[int] = None, workers: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    default_lean_workers(workers)
    mechanisms, discovered, failures = _collect_mechanisms()
    graph = _graph_payload(mechanisms, verify=verify, require_equations=require_equations,
                           all_lengths=all_lengths, max_chains=max_chains, workers=workers)
    benchmark = graph["benchmark"]
    passed = (
        not failures
        and graph["mechanism_count"] > 0
        and benchmark["compositional_edge_count"] > 0
        and graph["screened_chain_count"] > 0
        and ("verification" not in graph or graph["verification"]["passed"])
    )
    return (
        0 if passed else 1,
        {
            "command": "graph",
            "passed": passed,
            "lean_binary": find_lean_binary(),
            "discovered": discovered,
            "discovery_failures": failures,
            **graph,
        },
    )


def _load_certification_target(
    target: str, discovered: Optional[Dict[str, MechanismRecord]] = None,
) -> MechanismRecord:
    candidate = Path(target).expanduser()
    if candidate.suffix == ".json" or candidate.is_file():
        if not candidate.is_file():
            raise ValueError(f"{target}: mechanism file does not exist")
        return mechanism_from_json(candidate)
    try:
        return get_mechanism_by_id(target)
    except KeyError:
        if discovered is None:
            discovered = {}
        if not discovered:
            mechanisms, _, errors = _collect_mechanisms()
            if errors:
                raise ValueError("Mechanism discovery failed: " + " | ".join(errors)) from None
            discovered.update((m.mechanism_id, m) for m in mechanisms)
        if target not in discovered:
            raise ValueError(f"Unknown Lab mechanism {target!r}") from None
        return discovered[target]


def run_chain(targets: Sequence[str], require_equations: bool = False) -> Tuple[int, Dict[str, Any]]:
    discovered: Dict[str, MechanismRecord] = {}
    mechanisms = [_load_certification_target(t, discovered) for t in targets]
    pipeline = FormalGenPipeline()
    rows = [_register(pipeline, m, None) for m in mechanisms]
    failures = _failure_rows(rows)
    result = pipeline.certify_chain([m.mechanism_id for m in mechanisms], require_equations=require_equations)
    if not result["certified"]:
        failures.append(result["reason"])
    elif require_equations and not result["equation_witness_verified"]:
        failures.append("The selected path contains laws outside the supported arithmetic fragment")
    return (1 if failures else 0), {
        "command": "chain", "passed": not failures, "require_equations": require_equations,
        "failures": failures, "registrations": rows, **result,
    }


def run_certify(target: str, emit_lean: bool) -> Tuple[int, Dict[str, Any]]:
    mech = _load_certification_target(target)
    pipeline = FormalGenPipeline()
    row = _register(pipeline, mech, None)
    accepted = bool(row.get("accepted"))
    failures = _failure_rows([row])
    if accepted and not row.get("lean_kernel_verified"):
        failures.append("live Lean verification required")
    payload: Dict[str, Any] = {
        "command": "certify",
        **{key: row.get(key) for key in _SCOPE_FIELDS},
        "passed": not failures,
        "mechanism_id": mech.mechanism_id,
        "record_sha256": mech.sha256(),
        "lock_sha256": row.get("lean_lock_sha256"),
        "lean_kernel_verified": bool(row.get("lean_kernel_verified")),
        "lean": {
            "status": row.get("lean_status"),
            "lean_kernel_verified": bool(row.get("lean_kernel_verified")),
            "lock_sha256": row.get("lean_lock_sha256"),
        },
        "source_review": {
            "passed": row.get("source_review_passed"),
            "issues": row.get("source_review_issues", []),
        },
        "accepted": accepted,
        "receipt_hash": row.get("receipt_hash"),
        "canonical_receipt": (
            pipeline.acceptance_record(mech.mechanism_id).canonical_receipt
            if accepted or row.get("registered")
            else None
        ),
        "failures": failures,
    }
    if emit_lean:
        payload["lean_source"] = generate_mechanism_lean(mech)[0]
        if row.get("evaluated_laws"):
            payload["point_source"] = record_obligations(mech).lean(mech.sha256())
    return (1 if failures else 0), payload


def run_wires() -> Tuple[int, Dict[str, Any]]:
    vocab = canonical_wire_vocabulary()
    payload: Dict[str, Any] = {
        "command": "wires",
        "passed": True,
        "canonical_count": len(vocab),
        "vocabulary": vocab,
    }
    return 0, payload


def run_audit(directory: str, strict: bool, *, verify_lean: bool = False) -> Tuple[int, Dict[str, Any]]:
    target = Path(directory)
    if not target.is_absolute():
        cand = Path.cwd() / target
        target = cand if cand.exists() else (LAB_ROOT / target)
    target = target.resolve()
    if not target.is_dir():
        raise ValueError(f"{directory}: directory does not exist")

    mech_files = discover_mechanism_files(target)
    mechs: List[MechanismRecord] = []
    load_errors: List[str] = []
    for mf in mech_files:
        try:
            mechs.append(mechanism_from_json(mf))
        except ValueError as exc:
            load_errors.append(f"{_relative(mf)}: {exc}")

    audit = audit_theory_directory(target, mechs, verify_lean=verify_lean)
    if load_errors:
        audit["strict_failures"] = list(load_errors) + list(audit["strict_failures"])
        audit["strict_passed"] = False

    passed = (not load_errors) and (audit["strict_passed"] if strict else True)
    payload: Dict[str, Any] = {
        "command": "audit",
        "strict": bool(strict),
        "verify_lean": bool(verify_lean),
        "passed": passed,
        "load_errors": load_errors,
        **audit,
    }
    return (0 if passed else 1), payload


# --------------------------------------------------------------------------- #
# Human-readable output
# --------------------------------------------------------------------------- #
def _print_check(payload: Dict[str, Any]) -> None:
    mode = payload.get("mode")
    if payload.get("skipped") and payload.get("message"):
        print(payload["message"])
        return
    if mode == "paths":
        for row in payload["checked_files"]:
            status = "ok" if row.get("accepted") else "FAIL"
            print(f"[formalgen] file {status}: {row['path']}")
    else:
        corpus = payload.get("corpus") or {}
        if payload.get("corpus_skipped"):
            print("[formalgen] corpus: SKIPPED")
        elif corpus:
            print(
                f"[formalgen] corpus: {corpus.get('accepted', 0)}/{corpus.get('registered', 0)} "
                "mechanisms accepted"
            )
        if "discovered" in payload:
            print(
                f"[formalgen] discovered: {payload.get('discovered_accepted', 0)}/"
                f"{len(payload['discovered'])} mechanism files accepted"
            )
        for row in payload.get("discovered", []):
            if row.get("mechanism_id"):
                status = "ok" if row.get("accepted") else "FAIL"
                print(f"[formalgen]   {status}: {row['mechanism_id']} ({row['path']})")
        graph = payload.get("graph")
        if graph:
            bench = graph["benchmark"]
            print(
                "[formalgen] graph: "
                f"pairs={bench['total_directed_object_pairs']} "
                f"kg={bench['kg_edge_count']} typed={bench['typed_edge_count']} "
                f"compositional={bench['compositional_edge_count']} "
                f"prune={bench['compositional_pruning_fraction']:.3f} "
                f"screened={graph['screened_chain_count']} "
                f"by_length={graph['chains_by_length']}"
            )
        chain = payload.get("savant_chain") or {}
        if chain.get("skipped"):
            print("[formalgen] savant custody chain: SKIPPED")
        elif chain:
            status = chain.get("scope") if chain.get("certified") else "FAILED"
            print(
                f"[formalgen] savant custody chain: {status} "
                f"({' -> '.join(chain.get('chain') or [])})"
            )
    if "record_equations" in payload:
        equations = payload["record_equations"]
        draft_note = f" drafts={len(equations['drafts'])}" if equations.get("drafts") else ""
        print(f"[formalgen] record equations={equations['verified']}/{equations['checked']}{draft_note}")
    if "evidence_custody" in payload:
        ev = payload["evidence_custody"]
        print(f"[formalgen] seals={ev['verified_seals']}/{ev['files_scanned']} "
              f"resolved upstream={ev['resolved_upstream']}")
    for audit in payload.get("directory_audits", []):
        for adv in audit.get("advisories", []):
            if not adv.startswith("FG-REC-005") or payload["evidence_custody"]["external_upstream"]:
                print(f"[formalgen] advisory: {adv}")
    for failure in payload.get("failures", []):
        print(f"[formalgen] FAIL: {failure}")
    lean_bin = payload.get("lean_binary")
    kernel_note = (
        f"lean={lean_bin}" if lean_bin else "lean=unavailable (static audit only)"
    )
    verdict = "PASS" if payload.get("passed") else "FAIL"
    print(f"[formalgen] {verdict} ({kernel_note})")


def _print_graph(payload: Dict[str, Any]) -> None:
    if payload.get("discovery_failures"):
        for failure in payload["discovery_failures"]:
            print(f"[formalgen] FAIL: {failure}")
    bench = payload["benchmark"]
    print(f"[formalgen] mechanisms: {payload['mechanism_count']}")
    print(
        "[formalgen] fig.5: "
        f"pairs={bench['total_directed_object_pairs']} "
        f"kg={bench['kg_edge_count']} typed={bench['typed_edge_count']} "
        f"compositional={bench['compositional_edge_count']}"
    )
    print(
        "[formalgen] pruning: "
        f"typing={bench['typing_pruning_fraction']:.4f} "
        f"compositional={bench['compositional_pruning_fraction']:.4f} "
        f"retention(kg)={bench['kg_retention_fraction']:.4f} "
        f"retention(typed)={bench['typed_retention_fraction']:.4f} "
        f"exact_rational={bench['exact_rational_edge_count']}"
    )
    controls = bench.get("reference_controls")
    if controls:
        equations = controls["equation_verified"]
        print(f"[formalgen] controls: bridges={controls['matched']}/{controls['expected']} "
              f"equations={equations if equations is not None else 'not_run'} "
              f"correct rejections={controls['correct_rejections']}/{controls['expected_rejections']} "
              f"false positives={controls['false_positives']}")
    print(
        "[formalgen] chains: "
        f"screened={payload['screened_chain_count']} "
        f"unresolved={payload['chains_with_unresolved_conditions']} truncated={payload['truncated']} "
        f"by_length={payload['chains_by_length']} "
        f"boundary_edges={payload['compositional_boundary_edges']} "
        f"rejected={payload['rejected_chain_count']}"
    )
    if "verification" in payload:
        report = payload["verification"]
        print(f"[formalgen] verified={report['certified']}/{report['checked']} "
              f"equations={report['equation_witness']} interfaces={report['interface_witness']} "
              f"sealed_tables={report['sealed_table_chains']} failed={report['failed']}")
        print(f"[formalgen] verified witness set SHA256 {report['verified_witnesses_sha256']}")
        for step in report["opaque_steps"][:5]:
            print(f"[formalgen]   {step['mechanism_id']}.{step['morphism_id']} "
                  f"only_gap={step['only_gap_chains']} affected={step['affected_chains']}")
        for failure in report["failures"]:
            print(f"[formalgen] FAIL: {failure}")
    else:
        for chain in payload["sample_chains"]:
            print(f"[formalgen]   chain[{chain['length']}]: {chain['chain_id']}")
    print(f"[formalgen] {'PASS' if payload['passed'] else 'FAIL'}")


def _print_chain(payload: Dict[str, Any]) -> None:
    print(f"[formalgen] {payload['chain_id']}")
    print(f"[formalgen] scope={payload.get('scope')} kernel={(payload.get('point') or {}).get('status')}")
    proof = payload.get("chain_proof") or {}
    for obs in proof.get("observations", []):
        print(f"[formalgen] {obs['mechanism_id']} {obs['method']} evidence={obs['evidence_sha256']}")
    for transfer in proof.get("exact_transfers", []):
        print("[formalgen] transfer", " ".join(f"{k}={v}" for k, v in transfer.items()))
    for step in proof.get("interface_steps", []):
        if step["independent_fields"]:
            print(f"[formalgen] {step['mechanism_id']}.{step['morphism_id']} "
                  f"independent {step['independent_source']} fields={step['independent_fields']} "
                  f"input_matches_example={step['input_matches_example']}")
    if payload.get("computed_output") is not None:
        print("[formalgen] computed output", " ".join(f"{k}={v}" for k, v in payload["computed_output"].items()))
    elif proof.get("exact_states"):
        print("[formalgen] final domain witness", " ".join(f"{k}={v}" for k, v in proof["exact_states"][-1].items()))
    for assumption in proof.get("combined_assumptions", []):
        print(f"[formalgen] assumption: {assumption}")
    for field in ("opaque_laws", "unresolved_conditions", "failures"):
        for item in payload.get(field, []):
            print(f"[formalgen] {field}: {item}")
    print(f"[formalgen] {'PASS' if payload['passed'] else 'FAIL'}")


def _print_certify(payload: Dict[str, Any], emit_lean: bool) -> None:
    print(f"[formalgen] mechanism: {payload['mechanism_id']}")
    print(f"[formalgen] record_sha256: {payload['record_sha256']}")
    print(
        f"[formalgen] lean: {payload['lean']['status']} "
        f"(lock_sha256={payload['lock_sha256']})"
    )
    print(f"[formalgen] scope={payload['scope']} point={payload['point_status']} "
          f"numerics={payload['numerical_status']}")
    for obs in payload.get("observations") or []:
        print(f"[formalgen] {obs['theorem']} {obs['method']} evidence={obs['evidence_sha256']}")
    for field in ("opaque_laws", "unresolved_conditions"):
        for item in payload.get(field) or []:
            print(f"[formalgen] {field}: {item}")
    for issue in payload["source_review"]["issues"]:
        print(f"[formalgen] source review: {issue}")
    print(f"[formalgen] receipt_hash: {payload.get('receipt_hash')}")
    for audit in payload.get("directory_audits", []):
        for adv in audit.get("advisories", []):
            print(f"[formalgen] advisory: {adv}")
    for failure in payload.get("failures", []):
        print(f"[formalgen] FAIL: {failure}")
    print(f"[formalgen] {'PASS' if payload['passed'] else 'FAIL'}")
    if emit_lean and payload.get("lean_source"):
        print(payload["lean_source"])
        if "point_source" in payload:
            print(payload["point_source"])


def _print_wires(payload: Dict[str, Any]) -> None:
    print(f"[formalgen] canonical wire vocabulary ({payload['canonical_count']} labels):")
    for canon, aliases in payload["vocabulary"].items():
        alias_str = ", ".join(a for a in aliases if a != canon) or "(canonical only)"
        print(f"  {canon:32s} <- {alias_str}")


def _print_audit(payload: Dict[str, Any]) -> None:
    print(f"[formalgen] audit directory: {payload['directory']}")
    print(
        f"[formalgen] mechanisms={payload['mechanism_count']} "
        f"chained={payload['chained_mechanism_count']} "
        f"isolated={payload['isolated_mechanism_count']} "
        f"screened={payload['screened_chain_count']} truncated={payload['chains_truncated']} "
        f"by_length={payload['chains_by_length']}"
    )
    print(f"[formalgen] provenance: {payload['provenance_counts']}")
    ev = payload["evidence_custody"]
    print(
        f"[formalgen] evidence: files={ev['files_scanned']} valid={ev['valid_receipts']} "
        f"verified_seals={ev['verified_seals']} upstream_resolved={ev['resolved_upstream']} "
        f"invalid={len(ev['invalid_receipts'])} unchained={len(ev['unchained_receipts'])} "
        f"unlinked={len(ev['unlinked_evidence'])}"
    )
    if payload["sample_chains"]:
        print("[formalgen] screened chains in directory:")
        for ch in payload["sample_chains"][:8]:
            print(f"  chain[{ch['length']}]: {ch['chain_id']}")
    if payload["near_misses"]:
        print("[formalgen] top near-miss wires (fix these to unlock zero-search chains):")
        for nm in payload["near_misses"][:8]:
            tag = "EXIT->ENTRY" if nm["is_exit_to_entry"] else "internal"
            print(f"  [{tag}] {nm['donor']} -> {nm['recipient']} ({nm['reason']})")
    for adv in payload.get("advisories", []):
        print(f"[formalgen] advisory: {adv}")
    for err in payload.get("load_errors", []):
        print(f"[formalgen] LOAD ERROR: {err}")
    verdict = "PASS" if payload["passed"] else "FAIL"
    mode_tag = "strict" if payload["strict"] else "advisory"
    print(f"[formalgen] {verdict} ({mode_tag})")


# --------------------------------------------------------------------------- #
# Argument parsing / entry point
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="formalgen",
        description="FormalGen category-theoretic verification CLI (Lean 4).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser(
        "check", help="register mechanisms through the full FormalGen pipeline"
    )
    check.add_argument("paths", nargs="*", help="explicit *.mechanism.json files to check")
    check.add_argument("--json", dest="json_output", action="store_true", help="strict JSON output")
    check.add_argument("--require-equations", action="store_true",
                       help="require live equation witnesses for every law of each checked record")
    check.add_argument(
        "--changed",
        action="store_true",
        help="only run when staged paths touch FORMALGEN, FORMULA v2_3 or a mechanism file",
    )
    check.add_argument(
        "--skip-corpus", action="store_true", help="skip the built-in corpus and custody chain"
    )
    check.add_argument(
        "--workers", type=int, default=None,
        help="max parallel Lean workers (default: min(cpu_count, 12), or FORMALGEN_WORKERS)",
    )

    graph = subparsers.add_parser("graph", help="Fig. 5 pruning metrics and screened candidates")
    graph.add_argument("--verify", action="store_true", help="kernel-check every screened chain")
    graph.add_argument("--require-equations", action="store_true",
                       help="verify all screened chains and fail if any selected law is opaque")
    graph.add_argument("--all-lengths", action="store_true",
                       help="traverse paths of distinct mechanisms beyond pairs and triples")
    graph.add_argument("--max-chains", type=int, default=None,
                       help=f"maximum screened chains before truncation (default: {GRAPH_MAX_CHAINS})")
    graph.add_argument("--workers", type=int, default=None,
                       help="max parallel Lean workers (default: min(cpu_count, 12), or FORMALGEN_WORKERS)")
    graph.add_argument("--json", dest="json_output", action="store_true", help="strict JSON output")

    chain = subparsers.add_parser("chain", help="check an ordered path at an exact witness")
    chain.add_argument("targets", nargs="+", help="mechanism IDs or *.mechanism.json paths")
    chain.add_argument("--require-equations", action="store_true", help="fail if any path law is opaque")
    chain.add_argument("--json", dest="json_output", action="store_true", help="strict JSON output")

    certify = subparsers.add_parser("certify", help="certify one mechanism by id or file path")
    certify.add_argument("target", help="corpus mechanism id or *.mechanism.json path")
    certify.add_argument("--json", dest="json_output", action="store_true", help="strict JSON output")
    certify.add_argument("--emit-lean", action="store_true", help="emit the generated Lean source")

    wires = subparsers.add_parser("wires", help="list canonical wire labels and aliases")
    wires.add_argument("--json", dest="json_output", action="store_true", help="strict JSON output")

    audit = subparsers.add_parser(
        "audit", help="audit compositional chaining, provenance, and evidence receipt custody"
    )
    audit.add_argument("directory", help="theory directory containing *.mechanism.json files")
    audit.add_argument("--strict", action="store_true", help="fail closed on isolated islands or unchained receipts")
    audit.add_argument("--verify-lean", action="store_true", help="re-verify each sealed mechanism with live Lean 4")
    audit.add_argument("--json", dest="json_output", action="store_true", help="strict JSON output")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check":
            code, payload = run_check(args.paths, args.changed, args.skip_corpus,
                                      require_equations=args.require_equations,
                                      workers=args.workers)
            if args.json_output:
                emit_json(payload)
            else:
                _print_check(payload)
            return code
        if args.command == "graph":
            code, payload = run_graph(verify=args.verify, require_equations=args.require_equations,
                                      all_lengths=args.all_lengths, max_chains=args.max_chains,
                                      workers=args.workers)
            if args.json_output:
                emit_json(payload)
            else:
                _print_graph(payload)
            return code
        if args.command == "chain":
            code, payload = run_chain(args.targets, args.require_equations)
            if args.json_output:
                emit_json(payload)
            else:
                _print_chain(payload)
            return code
        if args.command == "certify":
            code, payload = run_certify(args.target, args.emit_lean)
            if args.json_output:
                emit_json(payload)
            else:
                _print_certify(payload, args.emit_lean)
            return code
        if args.command == "wires":
            code, payload = run_wires()
            if args.json_output:
                emit_json(payload)
            else:
                _print_wires(payload)
            return code
        if args.command == "audit":
            code, payload = run_audit(args.directory, args.strict, verify_lean=args.verify_lean)
            if args.json_output:
                emit_json(payload)
            else:
                _print_audit(payload)
            return code
    except (KeyError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[formalgen] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
