"""Check only the threshold and binary capacity implications.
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
PIN = "624b2f9030de25afb65a53dc6a6321a1c77abb514740a32c020c4c7327962609"


def verify():
    source = (HERE/"Boundary.lean").read_text()
    skeleton, digest = extract_locked_skeleton(source)
    if digest != PIN or skeleton.count("<PROOF_SLOT:") != 4:
        raise ValueError("unexpected theorem change")
    mutant = source.replace("0 < e \u2227 e \u2264 j", "0 < e \u2227 e < j")
    if verify_repair_preserves_lock(source, mutant)[0]:
        raise ValueError("mutation accepted")
    result = certify_lean_source(source, original_locked_source=skeleton, timeout_seconds=60)
    names = result.compiler_output.strip().splitlines()
    if (not result.passed or result.status != "lean_kernel_verified" or len(names) != 4
            or not all(n.startswith("'Boundary.") for n in names)):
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
