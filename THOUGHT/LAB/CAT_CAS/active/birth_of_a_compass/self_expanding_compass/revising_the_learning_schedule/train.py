"""Ask the inherited source learner to diagnose a deficit, revise the schedule and try its revision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
import sys

from records import LEARN,ANCESTOR,check,sources,save,parent_choice
from instrument_process import run,tasks
from remember import reopen

FILES = ("PROTOCOL.md","records.py","changing_sources.py","plans.py","reader_process.py",
         "instrument_process.py","train.py")


def main(mode):
    weights,model = reopen(ANCESTOR)
    spec = [model[0],parent_choice()]
    stages = ["fit","fit","validate"]
    result = run("learn",[spec,len(tasks("fit")),len(tasks("validate"))],stages)
    study = result["data"]
    print("Choice",study["selection"],study["decision"])
    result.update(ancestor=ANCESTOR,reader=spec,sources=sources(*FILES))
    save("experience.holo",mode,result,LEARN)


if __name__=="__main__":
    main(*sys.argv[1:])
