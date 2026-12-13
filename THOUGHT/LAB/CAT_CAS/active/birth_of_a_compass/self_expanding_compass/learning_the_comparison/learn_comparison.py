"""Let alternative comparisons disagree, choose a trial and retain every surviving explanation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from random import Random

from instruments import (PARENT,Instrument,check,diagnose,hypotheses,ident,posterior,
                         predicate,programs,select)
from comparison_sources import development,panel
from bank_development import execute,performance

TRIALS = 18
MODES = ("active","random","restart")


def reveal(case,pick):
    return [execute(panel(case,i),pick,PARENT) for i in (1,2)]


def teach(mode,family):
    cases = development()
    universe = list(range(len(programs()))) if mode=="restart" else list(family)
    instruments = [Instrument(panel(case,0),case[3]) for case in cases]
    rows = [r.describe(j) for r in instruments for j in universe]
    groups = hypotheses(rows)
    label = list(range(len(rows)))
    Random(891890001).shuffle(label)
    known = success = 0
    open_ids = set(range(len(cases)))
    trials = []
    width = len(universe)
    for turn in range(TRIALS):
        masks,terms,error = posterior(groups,known,success)
        options = [i for i in label if i//width in open_ids]
        def strength(i):
            yes = sum(k>>i&1 for k in masks)
            return min(yes,len(masks)-yes)
        slot = options[0] if mode=="random" else max(options,key=strength)
        i,k = divmod(slot,width)
        program = universe[k]
        open_ids.remove(i)
        engine = instruments[i]
        pick = engine.launch(program)
        lock = ident([known,success,slot,pick])
        outcomes = reveal(cases[i],pick)
        check(lock==ident([known,success,slot,pick]),"Changed proposal")
        good,bad,failed = performance(outcomes,pick)
        trials.append(dict(slot=slot,program=program,calibration=ident(vars(engine.w)),
                           pick=pick,lock=lock,outcomes=outcomes,won=good,bad=bad,
                           paid_failure=failed,split=strength(slot),alternatives=len(masks),
                           minimum_error=error,shortest=len(terms)))
        known |= 1<<slot
        success |= good<<slot
    masks,terms,error = posterior(groups,known,success)
    return dict(mode=mode,universe=universe,inputs=rows,trials=trials,
                vectors=len(groups),count=sum(map(len,groups.values())),
                shortest=terms,minimum_error=error,survivors=sum(len(groups[k]) for k in masks),
                signature=ident([groups[k] for k in masks]),
                remaining=len(masks),unopened=sorted(open_ids))


def restore(record,feedback):
    check(len(feedback)==len(record["trials"])==TRIALS,"Missing feedback")
    groups = hypotheses(record["inputs"])
    known = success = 0
    for r,b in zip(record["trials"],feedback,strict=True):
        slot = r["slot"]
        check(not known>>slot&1 and b in (0,1),"Invalid trial")
        known |= 1<<slot
        success |= b<<slot
    masks,terms,error = posterior(groups,known,success)
    check(ident([groups[k] for k in masks])==record["signature"] and
          ident(terms)==ident(record["shortest"]) and error==record["minimum_error"],
          "Unstable comparison")
    return terms


def learn():
    reason = diagnose()
    check(reason["trigger"],"No behavioral tie with unequal work")
    family = reason["family"]
    results = {}
    for mode in MODES:
        r = teach(mode,family)
        results[mode] = r
        print(mode,"outcomes",[t["won"] for t in r["trials"]],"minimum",r["minimum_error"],
              "survivors",r["survivors"],"shortest",len(r["shortest"]),flush=True)
    active = results["active"]
    bits = [r["won"] for r in active["trials"]]
    terms = restore(active,bits)
    diff = []
    for i in range(len(development())):
        data = dict(zip(family,active["inputs"][i*len(family):(i+1)*len(family)],strict=True))
        j,_ = select(family,terms,data)
        if j!=reason["incumbent"]:
            diff.append(i)
    accepted = bool(diff) and active["minimum_error"]<TRIALS-sum(bits)
    return dict(accepted=accepted,diagnosis=reason,learners=results,changed=diff)
