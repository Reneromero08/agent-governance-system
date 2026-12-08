#!/usr/bin/env python3
"""_lib/holo_schema.py - Strict `.holo` v1.4.0 validator and canonical digest helper (Pass L1-08).

Pure Python stdlib. Validates structural fields, monotonic chained path history,
forbidden answer-smuggling keys, and tamper-evident `object_digest`.

Usage:
  python3 THOUGHT/LAB/CAT_CAS/_lib/holo_schema.py --self-test
"""
from __future__ import annotations

import hashlib
import json
import sys
from typing import Any, Dict, List

SCHEMA_FAMILY = "CAT_CAS_HOLO_GEOMETRY"
SCHEMA_VERSION = "1.4.0"
INTEGRITY_PROFILE = "HOLO_RUNTIME_INTEGRITY_V1"
VALID_MODES = {"native_holo", "hybrid", "materialized_fallback"}
VALID_LIFECYCLE = {"initialized", "evolved", "projected", "restored"}
FORBIDDEN_KEYS = {"secret_d", "hidden_factor", "p_factor", "q_factor", "cached_answer"}
REQUIRED_TOP = (
    "schema_family",
    "schema_version",
    "integrity_profile",
    "materialization_mode",
    "lifecycle_state",
    "geometry",
    "carrier",
    "evolution",
    "projection",
    "invariant_family",
    "restoration",
    "object_digest",
)


def compute_object_digest(obj: Dict[str, Any]) -> str:
    payload = {k: v for k, v in obj.items() if k != "object_digest"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _find_forbidden_keys(node: Any, prefix: str = "") -> List[str]:
    hits: List[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            if str(k).lower() in FORBIDDEN_KEYS:
                hits.append(full)
            hits.extend(_find_forbidden_keys(v, full))
    elif isinstance(node, list):
        for i, item in enumerate(node):
            hits.extend(_find_forbidden_keys(item, f"{prefix}[{i}]"))
    return hits


def validate_holo_object(obj: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if not isinstance(obj, dict):
        return ["H0: root must be JSON object"]

    for key in REQUIRED_TOP:
        if key not in obj:
            errs.append(f"H1: missing required key '{key}'")
    if errs:
        return errs

    if obj["schema_family"] != SCHEMA_FAMILY:
        errs.append(f"H2: invalid schema_family {obj['schema_family']!r}")
    if obj["schema_version"] != SCHEMA_VERSION:
        errs.append(f"H2: invalid schema_version {obj['schema_version']!r}")
    if obj["integrity_profile"] != INTEGRITY_PROFILE:
        errs.append(f"H2: invalid integrity_profile {obj['integrity_profile']!r}")
    if obj["materialization_mode"] not in VALID_MODES:
        errs.append(f"H3: invalid materialization_mode {obj['materialization_mode']!r}")
    if obj["lifecycle_state"] not in VALID_LIFECYCLE:
        errs.append(f"H3: invalid lifecycle_state {obj['lifecycle_state']!r}")

    smuggled = _find_forbidden_keys(obj)
    for key_path in smuggled:
        errs.append(f"H4: forbidden answer-smuggling key '{key_path}'")

    # Path history chain validation
    evo = obj.get("evolution", {})
    hist = evo.get("path_history", []) if isinstance(evo, dict) else None
    if not isinstance(hist, list):
        errs.append("H5: evolution.path_history must be a list")
    else:
        prev_post = None
        for idx, step in enumerate(hist):
            if not isinstance(step, dict):
                errs.append(f"H5: path_history[{idx}] must be an object")
                continue
            if step.get("index") != idx:
                errs.append(f"H5: non-monotonic path_history index at {idx}: {step.get('index')}")
            if prev_post is not None and step.get("pre_digest") != prev_post:
                errs.append(f"H5: broken digest chain at step {idx}")
            prev_post = step.get("post_digest")

    # Lifecycle consistency: restored requires restoration.restored == True
    rest = obj.get("restoration", {})
    if obj["lifecycle_state"] == "restored" and not (isinstance(rest, dict) and rest.get("restored") is True):
        errs.append("H6: lifecycle_state=='restored' requires restoration.restored==True")

    expected_digest = compute_object_digest(obj)
    if obj.get("object_digest") != expected_digest:
        errs.append(f"H7: object_digest mismatch (stored={str(obj.get('object_digest'))[:12]} != computed={expected_digest[:12]})")

    return errs


def seal_holo_object(obj: Dict[str, Any]) -> Dict[str, Any]:
    sealed = dict(obj)
    sealed["object_digest"] = compute_object_digest(sealed)
    return sealed


def self_test() -> int:
    canonical = seal_holo_object({
        "schema_family": SCHEMA_FAMILY,
        "schema_version": SCHEMA_VERSION,
        "integrity_profile": INTEGRITY_PROFILE,
        "materialization_mode": "native_holo",
        "lifecycle_state": "restored",
        "geometry": {"neutral": [0.0, 0.0], "basis": "fold_exchange", "coordinates": [1.0, -1.0]},
        "carrier": {"carrier_type": "software_orbit", "substrate_status": "software_reference"},
        "evolution": {
            "operator_id": "fold_step_v1",
            "path_history": [
                {"index": 0, "operator": "fwd", "pre_digest": "aaa", "post_digest": "bbb", "step_digest": "s0"},
                {"index": 1, "operator": "inv", "pre_digest": "bbb", "post_digest": "aaa", "step_digest": "s1"},
            ],
        },
        "projection": {"operator": "boundary_even_cos", "boundary_crossed": True},
        "invariant_family": {"relations": ["even_fold_orbit"]},
        "restoration": {
            "restored": True,
            "evidence_level": "software_path_roundtrip",
            "verification_scope": "dedicated_verification_copy",
            "closure_law": "inverse_path_reconstructs_initial_orbit_state",
        },
    })
    e_ok = validate_holo_object(canonical)

    # Tamper 1: lifecycle mutated without resealing
    tampered = json.loads(json.dumps(canonical))
    tampered["lifecycle_state"] = "evolved"
    e_tamper = validate_holo_object(tampered)

    # Tamper 2: forbidden answer-smuggling key even if resealed
    smuggle = json.loads(json.dumps(canonical))
    smuggle["geometry"]["secret_d"] = 42
    smuggle = seal_holo_object(smuggle)
    e_smuggle = validate_holo_object(smuggle)

    ok = (len(e_ok) == 0) and (len(e_tamper) > 0) and (len(e_smuggle) > 0)
    print(f"canonical_errs={len(e_ok)} tamper_errs={len(e_tamper)} smuggle_errs={len(e_smuggle)}")
    print(f"[holo_schema] self-test: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print("Run with --self-test to verify .holo v1.4.0 validator.")
    raise SystemExit(0)
