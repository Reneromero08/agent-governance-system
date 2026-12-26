"""Check the two finite-to-infinite implications of the product test.
FRAME: calibration
CARRIER: software_orbit
REPRO: PYTHONPATH="$PWD" python3 -B CAT_CAS/active/birth_of_a_compass/knowability_engine/conductor/closure.py --check
"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

HERE = Path(__file__).resolve().parent
PIN = "e7d8737addfc4b408cfa9a372b209c3e31e706ec8925d0ff0566bb21066f19d8"


def verify():
    source = (HERE/"Closure.lean").read_text()
    skeleton, digest = extract_locked_skeleton(source)
    if digest != PIN or skeleton.count("<PROOF_SLOT:") != 2:
        raise ValueError("unexpected theorem change")
    mutant = source.replace("F [i,j] = G [i,j]", "F [i,i] = G [i,i]")
    if mutant == source or verify_repair_preserves_lock(source, mutant)[0]:
        raise ValueError("mutation accepted")
    result = certify_lean_source(source, original_locked_source=skeleton, timeout_seconds=60)
    names = result.compiler_output.strip().splitlines()
    if (not result.passed or result.status != "lean_kernel_verified" or len(names) != 2
            or not all(n.startswith("'Closure.") for n in names)):
        raise ValueError((result.audit_errors, names))
    return dict(status=result.status, source=result.certificate_sha256,
                pin=digest, mutation_rejected=True, theorems=names)


if __name__ == "__main__":
    data = verify()
    path = HERE/"closure.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("proof receipt drift")
    print(data["status"], len(data["theorems"]))
