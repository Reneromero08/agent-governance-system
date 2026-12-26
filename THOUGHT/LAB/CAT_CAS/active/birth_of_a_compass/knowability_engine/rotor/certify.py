"""FormalGen and an explicit lock mutation for the shared margin proof.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from pathlib import Path
import sys
import json
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

HERE = Path(__file__).resolve().parent
PIN = "f1108de00ca63cf18a8c88969cfe1174b4faf7bf545f6227747153e41ea008a6"


def kernel():
    text = (HERE/"Transfer.lean").read_text()
    skeleton, pin = extract_locked_skeleton(text)
    if pin != PIN or skeleton.count("<PROOF_SLOT:") != 2:
        raise ValueError("lock drift")
    if verify_repair_preserves_lock(text, text.replace("err < gap", "err <= gap"))[0]:
        raise ValueError("weakened separation accepted")
    cert = certify_lean_source(text, original_locked_source=skeleton, timeout_seconds=60)
    names = cert.compiler_output.strip().splitlines()
    if (not cert.passed or cert.status != "lean_kernel_verified" or len(names) != 2
            or not all(n.startswith("'Transfer.") for n in names)):
        raise ValueError((cert.audit_errors, names))
    return dict(status=cert.status, source=cert.certificate_sha256,
                pin=pin, mutation_rejected=True, theorems=names)


if __name__ == "__main__":
    obj = kernel()
    dest = HERE/"kernel.json"
    if sys.argv[1:] == ["--record"]:
        with dest.open("x") as fp:
            fp.write(json.dumps(obj, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or obj != json.loads(dest.read_text()):
        raise ValueError("kernel receipt drift")
    print(obj["status"], len(obj["theorems"]))
