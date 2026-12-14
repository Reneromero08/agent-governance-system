"""Apply the frozen experiment and store only a witnessed, unique common period.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from functools import lru_cache
import sys

from observe import (COMPARISON,PLAN,CALIBRATION,HERE,check,delta,digest,extension,
                     ident,open_record,package,port,reopen,sparse)
from remember_relation import decode,fit,lock,save
from relation import apply,infer,controls

QUESTIONS = "7aa661fb1c205f6d4ccc5e39532722190fc39e5c1ba45b7a5625901c953a31ec"
KIND = "compass.measured_congruence.v1"
FILES = ("instrument.py","observe.py","relation.py","learn_period.py")


def seal(data):
    return package(KIND,dict(data=data,proof=lock(),sources={
        f:digest((HERE/f).read_bytes()) for f in FILES}),"remember_a_measured_congruence")


@lru_cache(None)
def recover(pin):
    raw = (HERE/"congruence.holo").read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    prior = reopen(COMPARISON)
    h,period = decode(data["weights"])
    check(raw==seal(data) and data["questions"]==QUESTIONS and data["parent"]==COMPARISON
          and data["native"]==ident(data["weights"]) and data["rollback"]==ident(prior)
          and [h,0]==decode(prior) and period>1 and
          data["diagnosis"]["decision"]["live"]==[period],"Bad period packet")
    return data["weights"]


def main(mode):
    check(mode in ("check","record"),"Bad mode")
    raw = (HERE/"questions.holo").read_bytes()
    request = open_record(raw,QUESTIONS,PLAN)
    prior = reopen(COMPARISON)
    size,bank = sparse(CALIBRATION)
    check(request["bank"]==ident([sorted(col) for col in bank]) and size==request["width"]
          and request["sensor"]==extension(decode(prior)[0]) and request["weights"]==COMPARISON
          and request["sources"]=={f:digest((HERE/f).read_bytes()) for f in FILES[:2]},
          "Calibration drift")
    def ask(pattern):
        return port(CALIBRATION,[pattern,[]])
    result = apply(bank,request["policy"]["tree"],ask)
    count = len(result["observed"])
    probes = request["policy"]["random"]
    random = [[delta(bank,a),ask(a)] for a in probes]
    print("learned",result,"random",random,flush=True)
    check(result["decision"]["status"]=="identified" and any(
        g>0 and x for g,x in result["observed"]),"No justified extension")
    period, = result["decision"]["live"]
    after,receipt = fit(prior,1,period)
    data = dict(parent=COMPARISON,rollback=ident(prior),questions=QUESTIONS,
                diagnosis=result,matched=infer(random[:count]),longer=infer(random),
                random=random,stress=controls(),fit=receipt,weights=after,native=ident(after))
    pin = save("congruence.holo",seal(data),mode=="record")
    check(recover(pin)==after,"Failed native comparison")


if __name__=="__main__":
    main(*sys.argv[1:])
