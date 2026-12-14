"""Run one locked cohort and carry all response-equivalent alternatives into the audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
import sys
from runpy import run_path
from forge import (ROOT,PRIOR,check,forecast,represent,combine,by_weight,LIMIT,SLOTS)
from development import estimate
from plan_search import launch,choose,execute
from diagnose import diagnose,learn
from seek import environments,challenge,exercise
from write_search import (PARENT,restore,decode,parent,sensor,ident,package,digest,
                          save,open_record)

# Legacy readers have their own top-level worlds and tiny modules.
fixtures = run_path(str(ROOT/"worlds.py"),run_name="join_fixtures")
draws,build = fixtures["draws"],fixtures["build"]
exhaustive = run_path(str(ROOT/"tiny.py"),run_name="join_micro")["exhaustive"]

PIN = "44994cb8e616b117cc1e3f45bde01b68e13d715ca72533f3a2009f53a994b5c2"
KIND = "compass.composed_search_families.v1"
BILLS = [(4096,512),(16384,2048),(LIMIT,SLOTS)]
FILES = ("worlds.py","challenge.py","tiny.py")
ARMS = ("learned","old","scratch","sparse","half","random")


def retention(native,code):
    before = parent["reopen"](PARENT)
    programs = sensor.decode(native)
    period = sensor.previous.decode(native)[1]
    check(sensor.decode(before)==programs and parent["decode"](before)==parent["decode"](native)
          and not decode(before),"Backwards compatibility")
    # Replay the two earlier small discovery suites without their challenge cases.
    base = list(environments())
    all_cases = base+list(challenge(base))
    for expr,cases in zip(programs,(base,all_cases),strict=True):
        check(all(exercise(*s)(expr) is None for s in cases),"Forgot how to measure")
    original = open_record((PRIOR/"forecast.holo").read_bytes(),PARENT,parent["KIND"])["data"]
    check(diagnose(programs[-1],period)==original["study"] and
          learn(programs[-1],period)==original["learning"],"Price model regression")
    return dict(old_sensor=[len(base),len(all_cases)],old_cost=original["study"]["counts"]["cases"],
                old_forecast=len(original["learning"]["log"]),small=exhaustive(code))


def predict(x,seed,controls,algorithm):
    sensor_expr,period,models,code,calibration = algorithm
    rec = represent(x,sensor_expr,period)
    arms = {}
    for budget,slots in (BILLS if controls else [BILLS[-1]]):
        plan = choose(rec,models,code,"learned",seed,budget,slots)
        prior = estimate(calibration,rec,plan)
        runs = launch(rec,models,code,seed,budget,slots)
        check(plan==runs["learned"]["plan"],"Decision changed after prediction")
        arms[str(budget)] = dict(arms=runs,estimate=prior,slots=slots)
    # Remove index memory completely. Require policy and outcome
    # identity, even on graphs where the table reader is unavailable.
    zero = choose(rec,models,code,"learned",seed,LIMIT,0)
    check(zero==choose(rec,models,code,"old",seed,LIMIT,0),"Lost fallback")
    result = execute(rec,zero,code,LIMIT,0)
    if zero["path"]=="prefix":
        check([result["visits"],result["mask"]]==by_weight(rec,LIMIT),"Direct search drift")
    return dict(source=ident(x),target=rec.target,responses=rec.responses,initial=rec.incumbent,
                dimensions=rec.dimensions,moves=rec.moves,plans=arms,zero=result,
                prices=[forecast([w],rec.dimensions) for w in models])


def main(mode,name):
    cohort = int(name)
    native,calibration = restore(PIN)
    code = decode(native)
    expr = sensor.decode(native)[-1]
    period = sensor.previous.decode(native)[1]
    models = parent["decode"](native)
    print("Restored",expr,period,models,code,flush=True)
    checks = retention(native,code)
    print("Old tasks and micro checks",checks,flush=True)
    rows = []
    for i,task in enumerate(draws(cohort)):
        # The construction witness and graph identifiers never pass
        # through the planner or its estimate of confidence.
        public,_ = build(cohort,i,task)
        entry = predict(public,500*cohort+i,task[0] in ("rank","nullity","generated","bounded"),
                        (expr,period,models,code,calibration))
        rows.append(entry)
        if len(rows)%36==0:
            print("cohort",cohort,"records",len(rows),flush=True)
    data = dict(parent=PIN,cohort=cohort,retention=checks,rows=rows,
                sources={f:digest((ROOT/f).read_bytes()) for f in FILES})
    raw = package(KIND,data,"preserve_minimum_claims_and_all_invisible_changes")
    check(open_record(raw,digest(raw),KIND)==data,"Cold packet mismatch")
    save("cohort"+name+".holo",raw,mode)


if __name__=="__main__":
    main(*sys.argv[1:])
