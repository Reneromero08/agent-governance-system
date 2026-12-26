"""Check only the algebraic part of the phase proof.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from pathlib import Path
import sys
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

HERE = Path(__file__).resolve().parent
PIN = "f95ea8ef7b0e0788caa0094463c30b95cd05f8d5bb1155a185ef5dff45e497c6"


def verify():
    source = (HERE/"Phase.lean").read_text()
    skeleton, digest = extract_locked_skeleton(source)
    if digest != PIN or skeleton.count("<PROOF_SLOT:") != 4:
        raise ValueError("unexpected theorem change")
    mutant = source.replace("9*d", "10*d")
    if verify_repair_preserves_lock(source, mutant)[0]:
        raise ValueError("mutation accepted")
    result = certify_lean_source(source, original_locked_source=skeleton, timeout_seconds=60)
    names = result.compiler_output.strip().splitlines()
    if (not result.passed or result.status != "lean_kernel_verified" or len(names) != 4
            or not all(n.startswith("'Phase.") for n in names)):
        raise ValueError((result.audit_errors, names))
    return dict(status=result.status, source=result.certificate_sha256,
                pin=digest, mutation_rejected=True, theorems=names)


if __name__ == "__main__":
    data = verify()
    path = HERE/"kernel.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("proof receipt drift")
    print(data["status"], len(data["theorems"]))
