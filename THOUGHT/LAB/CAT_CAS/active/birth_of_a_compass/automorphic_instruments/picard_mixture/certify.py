"""FormalGen lock and live Lean check for the observation theorem only.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite separation despite an arbitrary finite ban and the tag identity
OFF-FRAME: supplied pairwise disagreement outside every finite set
"""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock)

LOCK="c2defda6a2d71ec946966b6b23b72afe29f57b277099329c57dd2a941afa7eeb"


def certify():
    source=(ROOT/"Mixture.lean").read_text()
    frozen,pin=extract_locked_skeleton(source)
    if pin!=LOCK or frozen.count("<PROOF_SLOT:")!=3:
        raise ValueError("statement drift")
    mutant=source.replace("w i = 0 :=","w i = 1 :=",1)
    if mutant==source or verify_repair_preserves_lock(frozen,mutant)[0]:
        raise ValueError("mutation passed")
    result=certify_lean_source(source,original_locked_source=frozen)
    lines=result.compiler_output.strip().splitlines()
    if not result.passed or result.status!="lean_kernel_verified":
        raise ValueError((result.audit_errors,result.compiler_output))
    names=["filter","separate","tag"]
    if len(lines)!=3 or any(not line.startswith("'Mixture."+name+"' ")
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
