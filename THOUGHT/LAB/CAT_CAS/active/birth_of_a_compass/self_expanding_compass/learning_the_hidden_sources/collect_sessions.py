"""Reopen one native construction rule per cohort and install it blind at each new instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
import json
import sys

from apparatus import HERE,PARENT,START,SURVEY,CAL,LIMIT,check,save,parcel,digest,parent_choice
from link import Session
from fixture import world,draws
from choose_search import compress,ACTIVE,COMPARATORS
from remember import reopen,old
from apply_order import replay as regression

PIN = "9cd1e7d8835cc2371397accb97b896c3bf07550ff2d2d658f6c997de1f691453"
KIND = "compass.hidden_source_session.v1"
FILES = ("choose_search.py","collect_sessions.py")


def main(mode,key):
    c = int(key)
    weights,model = reopen(PIN)
    language,cursor,ordering,retained = regression(weights)
    rule = model[0]
    legacy = 8*ordering[0][1]+ordering[0][2]
    check(legacy==parent_choice(),"Wrong previous order")
    tasks = draws(c)
    print("Cold recovery",rule,legacy,retained["statistic"],flush=True)
    rows = []
    with Session("using",len(tasks),json.dumps([rule,legacy])) as reader:
        for i,spec in enumerate(tasks):
            each = world(*spec)
            z = each["rows"]
            check(reader.pay(z,[SURVEY,CAL])==START and len(z)==LIMIT,"Wrong calibration")
            prior = reader.concurrent(z[:START],len(COMPARATORS))
            active = reader.concurrent(z[START:],len(ACTIVE)+len(COMPARATORS))
            answer = reader.finish()
            rows.append(dict(source=each["stamp"],prior=compress(prior),active=compress(active),
                             forecasts=answer))
            if (i+1)%10==0:
                print("Recorded",i+1,flush=True)
    result = dict(cohort=c,model=PIN,order=PARENT,rule=rule,retention=retained,
                  rows=rows,sources={k:digest((HERE/k).read_bytes()) for k in FILES})
    raw = parcel(KIND,result,"preserve_unlabeled_models_and_paid_choices")
    save("locked"+key+".holo",mode,raw)


if __name__=="__main__":
    main(*sys.argv[1:])
