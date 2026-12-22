"""FormalGen lock and live Lean check for the observation theorem only.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
"""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock)

LOCK="780f7d2c6c3aae615c6a046151678fc6dea2384bfa3c88c322b20b359b5dd83b"


def certify():
    source=(ROOT/"Spatial.lean").read_text()
    frozen,pin=extract_locked_skeleton(source)
    if pin!=LOCK or frozen.count("<PROOF_SLOT:")!=2:
        raise ValueError("statement drift")
    mutant=source.replace("d + 3*h","d + 2*h",1)
    if mutant==source or verify_repair_preserves_lock(frozen,mutant)[0]:
        raise ValueError("mutation passed")
    result=certify_lean_source(source,original_locked_source=frozen)
    lines=result.compiler_output.strip().splitlines()
    if not result.passed or result.status!="lean_kernel_verified":
        raise ValueError(result.compiler_output)
    names=["separate","criterion"]
    if len(lines)!=2 or any(not line.startswith("'Spatial."+name+"' ")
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
