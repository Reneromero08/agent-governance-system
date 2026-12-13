"""Verify the live parent, locked joint measurement and executable descendant.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from functools import lru_cache

from bridge import HOME, INITIAL, PROOF, check, decode, digest, ident, runtime
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from geometry import SCHEMA_HASH, envelope, open_record, transition
from plastic import priors
from search_policy.checkpoint import reopen
from verifier import AUDITOR, version

KIND = "compass.paired_discovery.v1"
FOUND = "compass.paired_readers.v1"


@lru_cache(None)
def proof():
    code = (HOME/"Joint.lean").read_text()
    lock, key = extract_locked_skeleton(code)
    check(digest(code.encode()) == PROOF and lock.count("PROOF_SLOT:") == 5
          and verify_repair_preserves_lock(lock, code)[0], "Proof template drift")
    result = certify_lean_source(code, original_locked_source=lock)
    reports = [f"'Joint.{t}' does not depend on any axioms"
               for t in ("right", "left", "cancel", "restore")]
    reports.append("'Joint.unique' depends on axioms: [propext]")
    check(result.passed and result.status == "lean_kernel_verified" and
          result.certificate_sha256 == PROOF and result.lock_sha256 == key and
          result.compiler_output.splitlines() == reports, "Joint proof failed "+result.compiler_output[:800])
    return dict(source=PROOF, lock=key, lean=version(), auditor=AUDITOR,
                status=result.status, axioms=reports)


def wrap(kind, state):
    history, prev = [], {}
    for k in sorted(state):
        now = dict(prev, **{k: state[k]})
        history.append(transition(prev, now, "preserve_"+k, len(history)))
        prev = now
    return envelope(kind, state, history, "only two verified readings can release a program")


@lru_cache(None)
def seed(base):
    p, code, policy = reopen(base, INITIAL)
    weights = decode(base)["geometry"]["coordinates"]["proposal"]["weights"]
    return dict(base=base.decode(), previous=INITIAL, pattern=p, code=code, pilot=list(policy),
                weights=weights, layers=[], evidence=[], updates=[], proof=proof(),
                engine=runtime(), schema=SCHEMA_HASH)


def restore(raw, pin):
    check(digest(raw) == pin, "Invalid external commitment")
    if pin == INITIAL:
        data = seed(raw)
    else:
        data = open_record(raw, pin, KIND)
        original = seed(data["base"].encode())
        check(set(data) == set(original) and raw == wrap(KIND, data) and
              all(original[k] == data[k] for k in ("pattern", "code", "pilot", "proof",
                                                    "engine", "schema")), "Incompatible packet")
        check(1 <= len(data["layers"]) == len(data["evidence"]) == len(data["updates"]) <= 3,
              "Invalid chain length")
        check(data["updates"][-1]["parent"] == data["previous"] and
              data["updates"][-1]["next_weights"] == ident(data["weights"]), "Broken lineage")
    ranks = priors(data["weights"], data["layers"], data["code"], data["pilot"])
    return data, ranks
