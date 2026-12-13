"""Bind the earlier reader, proof source and exact producers of each new result.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from functools import lru_cache
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent/"learning_edits"))
from anchor import check, decode, digest, ident, pack
from enroll import ancestor, open_record, restart, wrap
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from verifier import AUDITOR, version

FIRST = "81a00c4914a7a217b5190cf73d49972f5006e016495eea566a2c7ebb73244fab"
PROOF = "2c62f836bdd59657aee5873c349b90d27a1f12033289f0633d44ffa1e1d9f4ac"
KIND = "compass.inquiry.v1"
TREE = "compass.inquiry_tree.v1"
SOURCE = "../learning_edits/edit3.holo"
FILES = ("PROTOCOL.md", "Inquire.lean", "panels_inquiry.py", "plan_inquiry.py",
         "inquiry_base.py", "inquiry_core.py", "inquiry_update.py", "cycle_inquiry.py",
         "inquiry_trial.py", "meter_inquiry.py", "audit_inquiry.py", SOURCE,
         "../learning_edits/native_updates.py", "../learning_edits/enroll.py",
         "../learning_edits/assessment.py", "../joint_invention/wave_readout.py")


@lru_cache(None)
def certificate():
    src = (HOME/"Inquire.lean").read_text()
    lock, key = extract_locked_skeleton(src)
    check(digest(src.encode()) == PROOF and lock.count("PROOF_SLOT:") == 6 and
          verify_repair_preserves_lock(lock, src)[0], "Changed proof")
    vote = certify_lean_source(src, original_locked_source=lock)
    reports = []
    for label in ("unseen", "unwind", "meter", "retain", "decision", "conflicts"):
        suffix = "does not depend on any axioms"
        if label in {"unwind", "conflicts"}:
            suffix = "depends on axioms: [propext, Quot.sound]"
        if label == "retain":
            suffix = "depends on axioms: [propext, Classical.choice, Quot.sound]"
        reports.append(f"'Inquire.{label}' "+suffix)
    check(vote.passed and vote.status == "lean_kernel_verified" and vote.lock_sha256 == key and
          vote.certificate_sha256 == PROOF and vote.compiler_output.splitlines() == reports,
          "Proof obligations failed "+vote.compiler_output[:450])
    return dict(compiler=version(), auditor=AUDITOR, lock=key, proof=PROOF,
                status=vote.status, axioms=reports)


def hashes(*files):
    return {k: digest((HOME/k).read_bytes()) for k in files}


def save(name, data, write):
    path = HOME/name
    raw = data if isinstance(data, bytes) else pack(data)+b"\n"
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Inconsistent "+name)
    return digest(raw)


def checked(name, pin):
    data = (HOME/name).read_bytes()
    check(digest(data) == pin, "Changed "+name)
    obj = decode(data)
    check(hashes(*obj["hashes"]) == obj["hashes"], "Producer changed")
    return obj


def cli(n):
    check(len(sys.argv) == n+2 and sys.argv[1] in ("record", "check"), "Use mode and pins")
    return (sys.argv[1]=="record", *sys.argv[2:])
