"""Request full-price orders through a one-bit instrument and preserve the deployed predictor family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from apparatus import HERE,check,digest,parcel,save,open_record
from induction import (INITIAL,CALIBRATION,FUTURE,select_orders,candidates,score_rules,
                       rebuild,winner,TRAIN)
import sys

KIND = "compass.learn_source_rule.v1"


def initial(purchase):
    bits = purchase(INITIAL)
    choices = select_orders(bits)
    log = purchase([choices[j] for j in CALIBRATION])
    return dict(survey=bits.hex(),orders=choices,cal=log.hex(),models=candidates(log))


def learn(purchases):
    examples = []
    for pay in purchases:
        state = initial(pay)
        extra = pay([state["orders"][i] for i in FUTURE])
        state.update(more=extra.hex(),later=[rebuild(r).predict(FUTURE,extra)
                                             for r in state["models"]])
        examples.append(state)
    (score,rule,picks),values = score_rules(examples)
    base = sum(r["later"][0] for r in examples)
    check(base>score,"No predictive gain")
    first = next(i for i,(r,a) in enumerate(zip(examples,picks,strict=True))
                 if a and r["later"][a]<r["later"][0])
    return dict(examples=examples,loss=score,baseline=base,search=values,chosen=picks,
                first=first,rule=rule)


def build(offered):
    learned = learn(offered)
    print("Selected",learned["rule"],"versus static",learned["loss"],learned["baseline"],
          "example",learned["first"],"picks",learned["chosen"],flush=True)
    return learned


def record(mode):
    from fixture import world
    from link import Session
    # All candidates share each paid history. Subsequent training
    # observations do not depend on any forecast model.
    specs = [("binary",0,kind,i) for kind,n in (("stable",12),("redraw",4)) for i in range(n)]
    with Session("learning",len(specs)) as learner:
        stamps = []
        for spec in specs:
            env = world(*spec,development=True)
            stamps.append(env["stamp"])
            learner.pay(env["rows"],[len(INITIAL),len(CALIBRATION),len(FUTURE)])
        result = learner.finish()
    files = ("PROTOCOL.md","apparatus.py","fixture.py","induction.py","buy.py","link.py")
    body = dict(study=result,stamps=stamps,source={k:digest((HERE/k).read_bytes()) for k in files})
    save("learning.holo",mode,parcel(KIND,body,"learn_the_forecast_construction_rule"))


if __name__=="__main__":
    record(*sys.argv[1:])
