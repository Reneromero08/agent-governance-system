"""Run each attempted extension from the committed parent alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
import subprocess
import sys

from growth import (ROOT,KIND,SOURCE,ancestor,check,cli,digest,files,fit,ident,
                    packet,priority,resume,restore,save)
from grow_planner import adapt,menu
from new_worlds import generate


def learn(stage,policy,weights,patterns):
    def catalogues(k,offset,n):
        return [menu(world) for world in generate(k,offset,n)]
    training = catalogues(stage,0,24)
    validation = [catalogues(k,10000,32) for k in range(1,stage+1)]
    return adapt(training,validation,policy,priority(weights),patterns)


def step(write,stage,pin):
    check(stage in (1,2),"Bad step")
    body,history,patterns = resume(pin,stage-1)
    before = body["weights"]
    new,log = learn(stage,history[-1],before,patterns)
    report = dict(stage=stage,parent=pin,before=ident(before),attempt=log,output=ident(new))
    trigger = log["trigger"]
    print("Step",stage,"failed installation",None if trigger is None else trigger["at"],
          "proposals",len(log["trials"]),"validation",
          [(v["before"]["solved"],v["after"]["solved"],v["losses"]) for v in log["validation"]],
          "proposed",new,flush=True)
    if not log["admit"]:
        save(f"rejection{stage}.json",report,write)
        raise ValueError("No validation gain or regression, retained previous reader")
    weights,bill = fit(before,history[1:]+[new])
    event = dict(report,native=ident(weights),fit=bill)
    events = body["events"]+[event]
    try:
        check(restore(weights,events)==history+[new],"New readout drift")
    except ValueError as error:
        save(f"rejection{stage}.json",dict(event,reason=str(error)),write)
        raise
    data = dict(body,weights=weights,events=events)
    child = packet(KIND,data)
    save(f"growth{stage}.holo",child,write)
    check(resume(digest(child),stage)[1]==history+[new],"Restart failed")


def run(write):
    pin = SOURCE
    snapshot = files()
    ledger = []
    for stage in (1,2):
        subprocess.run([sys.executable,"-B","-s","-u","expand_rules.py","step",
                        "record" if write else "check",str(stage),pin],cwd=ROOT,check=True)
        check(snapshot==files(),"Source changed between steps")
        raw = (ROOT/f"growth{stage}.holo").read_bytes()
        ledger.append(dict(parent=pin,pin=digest(raw),size=len(raw)))
        pin = digest(raw)
    save("lineage.json",dict(links=ledger,code=snapshot),write)


if __name__=="__main__":
    if sys.argv[1:2]==["step"]:
        sys.argv.pop(1)
        write,index,parent = cli(2)
        step(write,int(index),parent)
    else:
        run(*cli(0))
