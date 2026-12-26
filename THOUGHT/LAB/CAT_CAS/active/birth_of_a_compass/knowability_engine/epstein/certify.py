"""Check the lock, statement mutation and live kernel report.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock,
    pinned_lean_version)

PIN = "efd5f04b9fd653a6c07f8711ed36dac1f721896b92080f89206a8f2f6889aa36"


def verify():
    source = (ROOT / "Delay.lean").read_text()
    skeleton, digest = extract_locked_skeleton(source)
    if digest != PIN or skeleton.count("<PROOF_SLOT:") != 11:
        raise ValueError("skeleton drift")
    mutant = source.replace("q c x y < c)", "q c x y <= c)", 1)
    if mutant == source or verify_repair_preserves_lock(source,mutant)[0]:
        raise ValueError("boundary mutation not caught")
    result = certify_lean_source(source, original_locked_source=skeleton, timeout_seconds=60)
    if not result.passed or result.status != "lean_kernel_verified":
        raise ValueError((result.audit_errors,result.compiler_output))
    reports = result.compiler_output.strip().splitlines()
    if len(reports) != 11 or not all(line.startswith("'Delay.") for line in reports):
        raise ValueError(reports)
    return dict(status=result.status, toolchain=pinned_lean_version(),
                lock=digest, statement_mutation_rejected=True,
                source=result.certificate_sha256, kernel=reports)


if __name__=="__main__":
    out = verify()
    path = ROOT/"kernel.json"
    if sys.argv[1:]==["--check"]:
        if out != json.loads(path.read_text()):
            raise ValueError("certificate drift")
    elif sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(out,indent=2)+"\n")
    else:
        raise SystemExit("use --check or --record")
    print(out["status"],len(out["kernel"]),out["toolchain"])
