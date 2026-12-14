"""Evaluate a cold neural schedule against the frozen control policies without loading answer keys.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
import sys
from cursors import HERE,PREV,LIMIT,SLOTS,check,represent,choose,execute
from reuse import run
from calibrate_memory import finite,late
from streams import tasks,prepare,GENERATED
from store_schedule import (PARENT,decode,prior,reopen,digest,open_record,package,save,
                            ident,instruction)

PIN = "2a41419b2b64d798f67702a34f070d65320de0776281b2df3dbcb0daaaa177ec"
KIND = "compass.bounded_schedules.v1"
FILES = ("evaluate_policy.py","calibrate_memory.py","streams.py")


def regression(weights,code):
    expr,period,models,join = instruction(weights)
    original = open_record((PREV/"operators.holo").read_bytes(),PARENT,prior.KIND)["data"]["discovery"]
    r = represent(original["witness"]["problem"],expr,period)
    p = choose(r,models,join,"learned",0)
    check(p==original["plan"] and execute(r,p,join)==original["repair"],"Prior solution changed")
    study = open_record((HERE/"policy.holo").read_bytes(),PIN,"compass.batch_program.v1")["data"]
    first = represent(study["problem"],expr,period)
    check(run(first,models,join,code,full=True)==study["repair"],"Bad new solution")
    return dict(first=original["repair"],forced=late(expr,period,models,join,code),
                tests=finite(join,code))


def test(problem,curves,language,code):
    expr,period,models,join = language
    r = represent(problem,expr,period)
    regimes = (512,2048,SLOTS,LIMIT) if curves else (SLOTS,)
    trials = {str(s):run(r,models,join,code,s=s,full=(s==SLOTS)) for s in regimes}
    return dict(source=ident(problem),initial=r.incumbent,dimensions=r.dimensions,
                moves=r.moves,responses=r.responses,target=r.target,trials=trials)


def main(mode,key):
    cohort = int(key)
    weights = reopen(PIN)
    language,code = instruction(weights),decode(weights)
    checks = regression(weights,code)
    print("Cold recovery",language,code,checks["tests"],flush=True)
    rows = []
    for i,task in enumerate(tasks(cohort)):
        raw,_ = prepare(cohort,i,task)
        rows.append(test(raw,task[0] in GENERATED,language,code))
        if len(rows)%36==0:
            print("Processed",len(rows),flush=True)
    data = dict(parent=PIN,cohort=cohort,retention=checks,rows=rows,
                sources={f:digest((HERE/f).read_bytes()) for f in FILES})
    raw = package(KIND,data,"record_each_schedule_and_all_equivalent_recipes")
    check(open_record(raw,digest(raw),KIND)==data,"Bad loan")
    save("frozen"+key+".holo",raw,mode)


if __name__=="__main__":
    main(*sys.argv[1:])
