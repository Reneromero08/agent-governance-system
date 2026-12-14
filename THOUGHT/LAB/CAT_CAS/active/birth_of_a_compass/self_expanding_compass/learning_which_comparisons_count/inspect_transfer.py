"""Reconstruct both cohorts, independently verify every claim, and report the two predeclared comparisons.

FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from hashlib import sha256
import json
import sys

from rank_orders import ROOT,check
from banks import tasks
from independent_scan import inspect,tamper,bounded,translated_rows
from coverage_counts import audit
from paired_scores import report
from cursors import circuit

MODEL = "bd1a32352db4688cfec57aef16a188c8b5908f6468fd4699fccedc448b8b74d5"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path,pin):
    check(sha(path)==pin,"Wrong address")
    data = json.loads(path.read_bytes())
    restoration = data["restoration"]
    check(restoration["restored"] and restoration["pre_hash"]==restoration["post_hash"],
          "Unrestored loan")
    return data["geometry"]["coordinates"]


def development():
    packet = load(ROOT/"order.holo",MODEL)
    inputs = packet["sources"]
    check(all(sha(ROOT/file)==pin for file,pin in inputs.items()),"Changed development code")
    body = packet["data"]
    study = body["study"]
    check(study["learned"]["model"]==[1,3] and study["learned"]["code"]==[2,1,3,1,5]
          and study["learned"]["constant"]==[0,1,3,0,0],"Different hypothesis")
    minima = []
    for i,result in enumerate(study["attempts"]):
        problem,planted = (circuit(10261001,112,56,5) if not i else
                           circuit(3166001+i,98+i%27,48+i%10,5))
        n,D,N,A = problem
        initial = sum(1<<j for j in planted)
        words,t = translated_rows(n,D,A,initial)
        best,_ = bounded(words,t,planted)
        minima.append(best)
        for trial in result.values():
            mask = trial["mask"]
            check(mask is None or (mask.bit_count()==best and
                  translated_rows(n,D,A,mask)[1]==t),"Invalid repair")
        if not i:
            check(study["witness"]==problem,"Different initial failure")
    check(study["problem"]==problem and result["after"]["mask"] and not result["before"]["mask"],
          "Missing training repair")
    return minima


def main(mode,first,second):
    check(mode in ("check","record"),"Invalid command")
    groups,detail,rejections = [],[],0
    for c,pin in enumerate((first,second)):
        block = load(ROOT/f"answers{c}.holo",pin)
        check(block["parent"]==MODEL and block["cohort"]==c and
              block["sources"]=={name:sha(ROOT/name) for name in
                  ("apply_order.py","banks.py","probe_bank.py")},"Changed population")
        if c:
            check(previous==block["retention"],"Different regression")
        previous = block["retention"]
        check(previous["statistic"]==[1,3],"Did not recover the model")
        group = []
        for i,(task,r) in enumerate(zip(tasks(c),block["rows"],strict=True)):
            ref = inspect(c,i,task,r)
            if rejections==9*c and task[0]=="binary" and r["state"]:
                rejections += tamper(c,i,task,r)
            group.append((r,ref))
            detail.append(ref)
        groups.append(group)
    check(rejections==18,"Incomplete corruption tests")
    metrics = report(groups)
    data = dict(inputs=[first,second],policy=MODEL,minimum=development(),audit=detail,
                metrics=metrics,corruptions=rejections,placement=audit())
    raw = (json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"results.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw,"Result drift")
    print(metrics["primary"],metrics["intervals"],metrics["useful"],metrics["beats_both"])
    print("results.json",sha(path))


if __name__=="__main__":
    main(*sys.argv[1:])
