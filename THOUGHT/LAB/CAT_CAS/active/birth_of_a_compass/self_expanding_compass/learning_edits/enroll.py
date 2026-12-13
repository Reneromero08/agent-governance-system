"""Reopen each phase-editing policy from its weights and verify the formal evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
from functools import lru_cache

from anchor import FILES, PIN, ROOT, check, decode, digest, hashes, ident
from native_updates import extract, legacy, verify
from seal_joint import KIND as PREVIOUS, reopen
from receipt import open_record, wrap
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from verifier import AUDITOR, version

KIND = "compass.edit_rule.v1"
FOUND = "compass.triple_probes.v1"
PROOF = "196f09fdab56a2686d73053f45b9639ed7d6da37af407e3ac09204c9fb8cf729"


@lru_cache(None)
def certificate():
    source = (ROOT/"Change.lean").read_text()
    lock, key = extract_locked_skeleton(source)
    check(digest(source.encode()) == PROOF and lock.count("PROOF_SLOT:") == 6 and
          verify_repair_preserves_lock(lock, source)[0], "Changed obligations")
    r = certify_lean_source(source, original_locked_source=lock)
    reports = []
    for label in ("contrast", "marginal", "update", "localGap", "undo", "choice"):
        if label in ("undo", "choice"):
            suffix = "does not depend on any axioms"
        elif label in ("contrast", "localGap"):
            suffix = "depends on axioms: [propext, Classical.choice, Quot.sound]"
        else:
            suffix = "depends on axioms: [propext, Quot.sound]"
        reports.append(f"'Change.{label}' "+suffix)
    check(r.passed and r.status == "lean_kernel_verified" and r.lock_sha256 == key and
          r.certificate_sha256 == PROOF and r.compiler_output.splitlines() == reports,
          "Formal obligations failed "+r.compiler_output[:700])
    return dict(lock=key, source=PROOF, status=r.status, reports=reports,
                auditor=AUDITOR, compiler=version())


@lru_cache(None)
def ancestor(raw):
    reader = reopen(raw, PIN)
    parent = open_record(raw, PIN, PREVIOUS)
    inherited = decode(parent["parent"])["geometry"]["coordinates"]
    check(ident(reader.probes) == parent["summary"]["tables"], "Old measurements changed")
    return parent, inherited


def restart(raw, pin):
    check(digest(raw) == pin, "Reader substituted")
    if pin == PIN:
        parent, old = ancestor(raw)
        obj = dict(source=raw.decode(), journal=[], weights=parent["weights"],
                   runtime=hashes(*FILES), proof=certificate(),
                   limitations="Three signed sums over exact balanced public laws and one reference.")
    else:
        obj = open_record(raw, pin, KIND)
        check(wrap(KIND, obj) == raw and obj["proof"] == certificate() and
              obj["runtime"] == hashes(*FILES), "Changed interpreter")
        parent, old = ancestor(obj["source"].encode())
        check(1 <= len(obj["journal"]) <= 3 and
              obj["journal"][-1]["weights"] == ident(obj["weights"]), "Detached update")
    verify(parent, old, obj["weights"])
    rules = extract(parent["weights"], obj["weights"], obj["journal"])
    # Masks must be identical across arms. The original fixed margin
    # order is a control independent of earlier parameter drift.
    tables, _ = legacy(obj["weights"])
    _, margin = legacy(parent["weights"])
    return obj, rules, tables, margin
