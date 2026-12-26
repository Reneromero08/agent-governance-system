"""Certify the algebraic components of the local and global argument with FormalGen.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock)

LOCK="f1a97e533aabe6cd3872845b72cd224fc798aa0a14c8138be6aabbd342681f6e"


def certify():
    source=(ROOT/"Local.lean").read_text()
    frozen,pin=extract_locked_skeleton(source)
    if pin!=LOCK or frozen.count("<PROOF_SLOT:")!=3:
        raise ValueError("statement drift")
    mutant=source.replace("d=b :=","d=b+1 :=",1)
    if mutant==source or verify_repair_preserves_lock(frozen,mutant)[0]:
        raise ValueError("mutation passed")
    result=certify_lean_source(source,original_locked_source=frozen)
    lines=result.compiler_output.strip().splitlines()
    if not result.passed or result.status!="lean_kernel_verified":
        raise ValueError((result.audit_errors,result.compiler_output))
    names=["square","transport","sign_lock"]
    if len(lines)!=3 or any(not line.startswith("'Orbit."+name+"' ")
                             for name,line in zip(names,lines)):
        raise ValueError(lines)
    return dict(status=result.status,statement_lock=pin,source_hash=result.certificate_sha256,
                mutation_rejected=True,axioms=lines)


if __name__=="__main__":
    out=certify()
    dest=ROOT/"kernel.json"
    if sys.argv[1:]==["--check"]:
        if out!=json.loads(dest.read_text()):
            raise ValueError("certificate drift")
    elif not sys.argv[1:]:
        with dest.open("x") as f:
            f.write(json.dumps(out,indent=1)+"\n")
    else:
        raise ValueError("args")
    print(out)
