"""Check the prefix obstruction, signed complement and shared error inequalities.
FRAME: calibration
CARRIER: software_orbit
REPRO: PYTHONPATH="$PWD" python3 -B CAT_CAS/active/birth_of_a_compass/knowability_engine/gas/certify.py --check
"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

HERE = Path(__file__).resolve().parent
PIN = "530771547630fff7ba5c37d8e6edfec6a1c4e883491364842a4211ef7ab94060"


def verify():
    source = (HERE/"Gas.lean").read_text()
    skeleton, digest = extract_locked_skeleton(source)
    if digest != PIN or skeleton.count("<PROOF_SLOT:") != 9:
        raise ValueError("unexpected theorem change")
    mutant = source.replace("2*z=x+y", "2*z=x+y + 1")
    if mutant == source or verify_repair_preserves_lock(source, mutant)[0]:
        raise ValueError("mutation accepted")
    result = certify_lean_source(source, original_locked_source=skeleton, timeout_seconds=60)
    names = result.compiler_output.strip().splitlines()
    if (not result.passed or result.status != "lean_kernel_verified" or len(names) != 9
            or not all(n.startswith("'Gas.") for n in names)):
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
