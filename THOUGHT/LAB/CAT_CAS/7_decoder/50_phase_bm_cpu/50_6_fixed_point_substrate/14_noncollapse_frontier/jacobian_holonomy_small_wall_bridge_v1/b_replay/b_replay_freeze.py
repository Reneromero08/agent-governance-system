"""Bounded replay class (B_replay) freeze validator.

This module freezes the adversary class defined by
``ANSWER_CACHE_EXCLUSION.md`` section 2 into a machine-checkable spec and
decides which of the four allowed result tokens a campaign manifest justifies.

Scope of this validator, stated plainly:
  - it checks structure, custody ordering, split discipline, capacity
    separation, predictor-suite completeness, and intervention presence;
  - it does NOT check physics, and passing it is NOT evidence of a relational
    carrier;
  - it cannot promote anything. It can only refuse a claim or narrow it.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "b_replay_spec.json"

CUSTODY_INVALID = "BOUNDED_REPLAY_CUSTODY_INVALID"
NOT_REJECTED = "BOUNDED_REPLAY_CLASS_NOT_REJECTED"
RAW_TABLE_ONLY = "RAW_ANSWER_TABLE_REJECTED_ONLY"
CLASS_REJECTED = "BOUNDED_REPLAY_CLASS_REJECTED"

ALLOWED_TOKENS = (CUSTODY_INVALID, NOT_REJECTED, RAW_TABLE_ONLY, CLASS_REJECTED)


def load_spec(path: Path | None = None) -> Dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def canonical_spec(spec: Dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def spec_digest(spec: Dict[str, Any]) -> str:
    """SHA-256 of the canonical spec. A campaign must bind to this digest."""
    return hashlib.sha256(canonical_spec(spec).encode("utf-8")).hexdigest()


def spec_self_check(spec: Dict[str, Any]) -> List[str]:
    """Internal consistency of the frozen spec. Any error means do not run."""
    errs: List[str] = []
    b = spec["bounds"]
    carrier_bits = spec["carrier"]["carrier_bits"]
    lines = spec["carrier"]["lines"]

    if b["max_source_authored_bits"]["value"] != carrier_bits:
        errs.append("max_source_authored_bits must equal carrier_bits")
    if b["max_lookup_entries"]["value"] > lines:
        errs.append("max_lookup_entries must not exceed the carrier line count")
    if b["min_heldout_words"]["value"] < 2 * b["max_lookup_entries"]["value"]:
        errs.append(
            "min_heldout_words must be at least 2 * max_lookup_entries, "
            "otherwise capacity separation does not hold by counting"
        )
    if b["max_polynomial_degree"]["value"] < 1:
        errs.append("max_polynomial_degree must be positive")
    if b["min_fresh_replicates"]["value"] < 2:
        errs.append("min_fresh_replicates must be at least 2 (kill matrix HW-15)")

    training_max = b["max_training_word_length"]["value"]
    required = spec["challenge_grammar"]["required_heldout_coverage"]
    if "unseen_word_lengths" not in required:
        errs.append("held-out coverage must include unseen word lengths")

    if spec.get("status") != "DESIGN_ONLY_FROZEN_NO_LIVE_EXECUTION_AUTHORIZED":
        errs.append("spec status must remain design-only; live authority is not inherited")

    for name in ("raw_lookup_table", "public_group_law_simulator_without_carrier_input"):
        if name not in spec["predictor_suite_required"]:
            errs.append(f"predictor suite must include {name}")

    ids = [i["id"] for i in spec["causal_interventions"]]
    for required_id in ("carrier_off", "coupling_removed", "order_changed", "word_only"):
        if required_id not in ids:
            errs.append(f"causal interventions must include {required_id}")

    if training_max < 1:
        errs.append("max_training_word_length must be at least 1")
    return errs


def _custody_errors(m: Dict[str, Any]) -> List[str]:
    c = m.get("custody", {})
    errs: List[str] = []
    if not c.get("source_death_verified"):
        errs.append("source death not verified")
    if not c.get("source_descriptors_closed"):
        errs.append("source descriptors or IPC not closed")
    if c.get("source_visible_seed"):
        errs.append("source-visible challenge seed present")
    if c.get("shared_prng_state"):
        errs.append("shared PRNG state present")
    if not c.get("transport_law_verified_pre_acquisition"):
        errs.append("transport law not verified pre-acquisition")

    verified = c.get("transport_law_verified_epoch")
    started = c.get("acquisition_started_epoch")
    if verified is None or started is None:
        errs.append("transport-law verification and acquisition epochs must both be recorded")
    elif int(verified) >= int(started):
        errs.append("transport-law verification is not strictly before acquisition")
    return errs


def _split_errors(m: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    b = spec["bounds"]
    s = m.get("splits", {})
    errs: List[str] = []
    if not s.get("disjoint"):
        errs.append("training and held-out splits are not disjoint")
    if int(s.get("heldout_words", 0)) < b["min_heldout_words"]["value"]:
        errs.append(
            f"heldout_words {s.get('heldout_words')} below frozen minimum "
            f"{b['min_heldout_words']['value']}"
        )
    if int(s.get("heldout_min_length", 0)) <= b["max_training_word_length"]["value"]:
        errs.append("held-out words do not exceed the frozen training length")
    if int(s.get("fit_sessions", 0)) > b["max_fit_sessions"]["value"]:
        errs.append("fit sessions exceed the frozen maximum")
    train_lengths = s.get("training_word_lengths", [])
    if any(int(x) > b["max_training_word_length"]["value"] for x in train_lengths):
        errs.append("a training word exceeds the frozen training length")
    return errs


def _predictor_errors(m: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    b = spec["bounds"]
    errs: List[str] = []
    provided = {p.get("name") for p in m.get("predictors", [])}
    missing = [n for n in spec["predictor_suite_required"] if n not in provided]
    if missing:
        errs.append("predictor suite incomplete: " + ", ".join(sorted(missing)))
    for p in m.get("predictors", []):
        if int(p.get("state_dim", 0)) > b["max_predictor_state_dim"]["value"]:
            errs.append(f"predictor {p.get('name')} exceeds state dimension bound")
        if int(p.get("lookup_entries", 0)) > b["max_lookup_entries"]["value"]:
            errs.append(f"predictor {p.get('name')} exceeds lookup entry bound")
        if int(p.get("automaton_states", 0)) > b["max_automaton_states"]["value"]:
            errs.append(f"predictor {p.get('name')} exceeds automaton state bound")
        if int(p.get("circuit_nodes", 0)) > b["max_arithmetic_circuit_nodes"]["value"]:
            errs.append(f"predictor {p.get('name')} exceeds circuit node bound")
        if int(p.get("polynomial_degree", 0)) > b["max_polynomial_degree"]["value"]:
            errs.append(f"predictor {p.get('name')} exceeds polynomial degree bound")
    return errs


def _capacity_separation(m: Dict[str, Any], spec: Dict[str, Any]) -> bool:
    """Raw-table exclusion is a counting statement, not a fit."""
    b = spec["bounds"]
    heldout = int(m.get("splits", {}).get("heldout_words", 0))
    table_entries = int(b["max_lookup_entries"]["value"])
    authored = int(m.get("custody", {}).get("source_authored_bits", 0))
    carrier_bits = int(spec["carrier"]["carrier_bits"])

    table_covers = table_entries >= heldout
    authored_within = authored <= carrier_bits

    raw = next(
        (p for p in m.get("predictors", []) if p.get("name") == "raw_lookup_table"),
        None,
    )
    raw_fails = raw is not None and raw.get("heldout_pass") is False

    return (not table_covers) and authored_within and raw_fails


def _intervention_errors(m: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    got = m.get("interventions", {})
    for i in spec["causal_interventions"]:
        r = got.get(i["id"])
        if r is None:
            errs.append(f"intervention {i['id']} not reported")
        elif not r.get("passed"):
            errs.append(f"intervention {i['id']} did not pass")
    return errs


def _candidate_errors(m: Dict[str, Any]) -> List[str]:
    c = m.get("candidate_model", {})
    errs: List[str] = []
    if not c.get("present"):
        errs.append("no candidate transport model")
        return errs
    if not c.get("heldout_composition_pass"):
        errs.append("candidate model failed held-out composition")
    err = c.get("heldout_error")
    thr = c.get("threshold")
    if err is None or thr is None:
        errs.append("candidate held-out error or frozen threshold missing")
    elif float(err) > float(thr):
        errs.append("candidate held-out error exceeds the frozen threshold")
    if int(c.get("generator_maps", 0)) < 1:
        errs.append("candidate model has no frozen generator map")
    if c.get("per_word_refit"):
        errs.append("candidate refits a separate response per word (replay, not composition)")
    return errs


def _replicate_errors(m: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    reps = m.get("replicates", [])
    need = spec["bounds"]["min_fresh_replicates"]["value"]
    errs: List[str] = []
    if len(reps) < need:
        errs.append(f"only {len(reps)} fresh replicates, {need} required")
    if any(not r.get("pass") for r in reps):
        errs.append("a fresh replicate failed; no aggregate may rescue it")
    return errs


def validate_campaign(
    manifest: Dict[str, Any], spec: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    """Return the strongest honest token for this manifest, with reasons."""
    spec = spec or load_spec()
    spec_errs = spec_self_check(spec)
    if spec_errs:
        return {
            "token": NOT_REJECTED,
            "reasons": ["spec invalid: " + e for e in spec_errs],
            "checks": {},
        }

    if manifest.get("spec_digest") != spec_digest(spec):
        return {
            "token": CUSTODY_INVALID,
            "reasons": ["manifest does not bind to the frozen spec digest"],
            "checks": {},
        }

    custody = _custody_errors(manifest)
    if custody:
        return {"token": CUSTODY_INVALID, "reasons": custody, "checks": {}}

    splits = _split_errors(manifest, spec)
    predictors = _predictor_errors(manifest, spec)
    capacity = _capacity_separation(manifest, spec)
    interventions = _intervention_errors(manifest, spec)
    candidate = _candidate_errors(manifest)
    replicates = _replicate_errors(manifest, spec)

    checks = {
        "custody": "pass",
        "splits": "pass" if not splits else "fail",
        "predictor_suite": "pass" if not predictors else "fail",
        "capacity_separation": "pass" if capacity else "fail",
        "interventions": "pass" if not interventions else "fail",
        "candidate": "pass" if not candidate else "fail",
        "replicates": "pass" if not replicates else "fail",
    }

    if splits or predictors:
        return {
            "token": NOT_REJECTED,
            "reasons": splits + predictors,
            "checks": checks,
        }

    if not capacity:
        return {
            "token": NOT_REJECTED,
            "reasons": [
                "capacity separation did not hold: the raw table was not excluded "
                "by counting, so no stronger class can be claimed"
            ],
            "checks": checks,
        }

    if interventions or candidate or replicates:
        return {
            "token": RAW_TABLE_ONLY,
            "reasons": interventions + candidate + replicates,
            "checks": checks,
        }

    return {
        "token": CLASS_REJECTED,
        "reasons": [
            "frozen bounded replay class failed; one receiver-side transport model "
            "predicted held-out words and passed the declared causal interventions"
        ],
        "checks": checks,
    }


if __name__ == "__main__":
    s = load_spec()
    errs = spec_self_check(s)
    print("spec_digest:", spec_digest(s))
    print("self_check:", "PASS" if not errs else errs)
    print("status:", s["status"])
    print("min heldout:", s["bounds"]["min_heldout_words"]["value"])
    print("max lookup entries:", s["bounds"]["max_lookup_entries"]["value"])
    ratio = s["bounds"]["min_heldout_words"]["value"] / s["bounds"]["max_lookup_entries"]["value"]
    print("heldout / lookup ratio:", ratio)
