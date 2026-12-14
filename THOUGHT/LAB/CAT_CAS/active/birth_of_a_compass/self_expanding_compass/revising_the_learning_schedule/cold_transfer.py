"""Run every frozen control and both the chosen and rejected programs after a cold restart.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
import sys

from records import ROOT,TRANSFER,check,save,sources
from instrument_process import tasks,run
from carry_revision import reopen
from reader_process import suite


def main(mode,pin,stage):
    check(stage in ("first","second"),"Invalid cohort")
    recovered = reopen(pin)
    i,g,adopt = recovered["program"]
    plans = suite([i,g])
    deployed = "proposed" if adopt else "duration"
    print("Cold",stage,recovered["spec"],i,g,deployed,flush=True)
    result = run("apply",[recovered["spec"],[i,g],len(tasks(stage))],[stage])
    check(len(result["data"])==len(tasks(stage)) and all(set(r)==set(plans) for r in result["data"]),
          "Missing comparison")
    result.update(stage=stage,model=pin,reader=recovered,plans=plans,deployed=deployed,
                  sources=sources("cold_transfer.py"))
    save(stage+".holo",mode,result,TRANSFER)


if __name__=="__main__":
    main(*sys.argv[1:])
