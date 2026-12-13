"""Authenticate a single inherited reader, FormalGen certificate and diagnostic histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"learning_edits"))
from anchor import check, decode, digest, ident, pack
from enroll import open_record, restart, wrap
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock

PARENT = "965b4a13d1179ba82ea66e2496474cc032d11048e14374a1a9aff0187c86491b"
SOURCE = "a69a57902b16eca813d689eb2ab8f50cb0aea2972f61afdbdab61fb7c8ab4069"
DECISION = "compass.rivals.v1"
INSTRUMENT = "compass.rival_instruments.v1"
FILES = ["PROTOCOL.md", "Rivals.lean", "relay_rivals.py", "hypotheses.py",
         "identify.py", "apply_rule.py", "audit_rivals.py", "../learning_edits/edit1.holo"]
ARMS = ("active", "passive", "inherited")


@lru_cache(None)
def certificate():
    text = (HERE/"Rivals.lean").read_text()
    template, pin = extract_locked_skeleton(text)
    check(digest(text.encode()) == SOURCE and template.count("PROOF_SLOT:") == 3 and
          verify_repair_preserves_lock(template, text)[0], "Proof obligations changed")
    result = certify_lean_source(text, original_locked_source=template)
    reports = ["'Rivals."+k+"' depends on axioms: [propext, Classical.choice, Quot.sound]"
               for k in ("survive", "unique")]
    reports.append("'Rivals.effect' depends on axioms: [propext, Quot.sound]")
    check(result.passed and result.status == "lean_kernel_verified" and
          result.certificate_sha256 == SOURCE and result.lock_sha256 == pin and
          result.compiler_output.splitlines() == reports, "Invalid proof "+result.compiler_output[:400])
    return dict(source=SOURCE, lock=pin, kernel=result.status, reports=reports)


def stamps():
    return {k: digest((HERE/k).read_bytes()) for k in FILES}


def save(key, value, write):
    path = HERE/key
    payload = value if type(value) is bytes else pack(value)+b"\n"
    if write and not path.exists():
        with path.open("xb") as handle:
            handle.write(payload)
    check(path.read_bytes() == payload, "Changed "+key)
    fingerprint = digest(payload)
    print(key, fingerprint, flush=True)
    return fingerprint


def reopen(file, pin, kind):
    raw = (HERE/file).read_bytes()
    obj = open_record(raw, pin, kind)
    check(wrap(kind, obj) == raw and obj["runtime"] == stamps() and
          obj["proof"] == certificate(), "Substitution")
    return obj


def options(n):
    check(len(sys.argv) == n+2 and sys.argv[1] in ("record", "check"), "Use mode and pins")
    return (sys.argv[1] == "record", *sys.argv[2:])
