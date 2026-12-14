"""Lock conditional claims in FormalGen and validate the anonymous packet provenance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
import sys

from construct import HERE,FILES,KIND,PARENT,check,digest,open_record,save,seal
from inherit import pack,extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock

PIN = "ad6858bb2daa5c57423f8445e51412040ee99eecd092b668db9821a4b18a394f"
PROOF = "37fd5605801f905d064940c13ab1289b522e040466041191068433796f178180"


def main(mode):
    text = (HERE/"Classes.lean").read_text()
    frozen,key = extract_locked_skeleton(text)
    check(digest(text.encode())==PROOF and frozen.count("PROOF_SLOT:")==3 and
          verify_repair_preserves_lock(frozen,text)[0],"Bad lock")
    vote = certify_lean_source(text,original_locked_source=frozen)
    reports = ["'Classes.identified' depends on axioms: [propext]",
               "'Classes.incompatible' does not depend on any axioms",
               "'Classes.unobserved' does not depend on any axioms"]
    check(vote.passed and vote.certificate_sha256==PROOF and vote.lock_sha256==key and
          vote.status=="lean_kernel_verified" and vote.compiler_output.splitlines()==reports,
          "Proof rejected "+vote.compiler_output[:200])
    raw = (HERE/"predictions.holo").read_bytes()
    body = open_record(raw,PIN,KIND)
    check(raw==seal(body) and body["parent"]==PARENT and body["sources"]=={
          f:digest((HERE/f).read_bytes()) for f in FILES},"Changed proposal")
    try:
        open_record(raw+b" ",PIN,KIND)
    except ValueError:
        pass
    else:
        raise ValueError("Failed alteration check")
    save("proof.json",pack(dict(pin=PIN,lock=key,proof=PROOF,status=vote.status,
                                statements=reports,rejected_tamper=True))+b"\n",mode)


if __name__=="__main__":
    main(*sys.argv[1:])
