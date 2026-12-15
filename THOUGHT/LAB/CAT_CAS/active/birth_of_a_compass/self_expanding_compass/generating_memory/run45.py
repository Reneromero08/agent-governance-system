"""Isolate induction, neural recall, rehearsal, frozen deployment and grading.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import subprocess
import sys

from link45 import fetch, seal, require, HERE, pin
from question45 import recover
from trial45 import apply, diagnose


def files():
    return {f:pin(HERE/f) for f in ("trial45.py","grade45.py","run45.py","protocol.md")}


def run(step,mode):
    policy,ref = fetch("policy45")
    require(policy["compiler"]==pin(HERE/"fork45.py") and
            policy["course"]==pin(HERE/"question45.py"),"timetable drift")
    if step=="predict":
        base,memory,parent = recover()
        require(parent==policy["reader"],"weights")
        print("memory",memory,policy["mode"],flush=True)
        old = diagnose(base,memory)
        books = apply(base,memory,policy)
        seal("predictions45",dict(policy=ref,inputs=files(),old=old,archive=books),mode)
    elif step=="score":
        from grade45 import score
        data,source = fetch("predictions45")
        require(data["inputs"]==files() and data["policy"]==ref,"changed predictions")
        report = score(data["archive"], data["old"],policy["mode"])
        seal("results45",dict(predictions=source,**report),mode)
    else:
        raise ValueError("unknown stage")


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for args in (("fit45.py",),("question45.py",),("run45.py","predict"),("run45.py","score")):
            subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("check","record"):
        run(*sys.argv[1:])
    else:
        raise SystemExit("run45.py check, or predict|score record|check")
