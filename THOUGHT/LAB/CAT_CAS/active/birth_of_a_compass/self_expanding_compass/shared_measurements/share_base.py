"""Pin all program sources and verify the six kernel obligations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from functools import lru_cache
from pathlib import Path
import sys

PLACE = Path(__file__).resolve().parent
sys.path.insert(0, str(PLACE.parent/"outside_handoff"))
from transfer_base import (PIN, READER, check, cli, decode, digest, ident, open_record, pack,
                           reopen, wrap)
from inquiry_core import origin, recall, unpack
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock

KIND = "compass.share_policy.v1"
FAMILIES = "compass.share_families.v1"
SOLUTIONS = "compass.share_instruments.v1"
PROOF = "013ece051eddd58a134c2c318e06422acd0ab08d532e9ee465b8550a826acaf9"
FILES = ("PROTOCOL.md","Shared.lean","fibers.py","share_base.py","fit_share.py","affine.py",
         "check_share.py",READER,"../outside_handoff/encode_sender.py","../outside_handoff/transfer_base.py",
         "../learning_to_inquire/inquiry_core.py","../learning_to_inquire/plan_inquiry.py")


@lru_cache(None)
def certificate():
    src = (PLACE/"Shared.lean").read_text()
    lock,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and lock.count("PROOF_SLOT:")==6 and
          verify_repair_preserves_lock(lock,src)[0], "Lock changed")
    vote = certify_lean_source(src,original_locked_source=lock)
    expected = []
    for k in ("triangle","removed","fixed","combine","impossible","loan"):
        detail = "depends on axioms: [propext]" if k=="fixed" else "does not depend on any axioms"
        expected.append(f"'Shared.{k}' "+detail)
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.certificate_sha256==PROOF and
          vote.lock_sha256==key and vote.compiler_output.splitlines()==expected,
          "Proof failure "+vote.compiler_output[:500])
    return dict(key=key,proof=PROOF,kernel=vote.status,reports=expected)


def hashes(*names):
    return {name:digest((PLACE/name).read_bytes()) for name in names}


def save(name,data,write):
    raw = data if type(data) is bytes else pack(data)+b"\n"
    path = PLACE/name
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw,"Changed "+name)
    pin = digest(raw)
    print(name,pin,flush=True)
    return pin


def load(name,kind,pin):
    raw = (PLACE/name).read_bytes()
    data = open_record(raw,pin,kind)
    check(raw == wrap(kind,data) and data["runtime"]==hashes(*FILES) and data["proof"]==certificate(),
          "Changed interpreter")
    return data


def seal(kind,data):
    return wrap(kind,dict(data, runtime=hashes(*FILES), proof=certificate()))
