"""Reconstruct public inputs and score the two committed sets together.

FRAME: readout
OFF-FRAME: independent evaluation of previously sealed minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from hashlib import sha256
import json
import sys

from judge import expected
from forge import ROOT,check
from worlds import draws
from summarize import summaries


def main(mode,pin,other):
    check(mode in ("record","check"),"Bad command")
    cohorts = []
    detail = []
    for c,address in enumerate((pin,other)):
        raw = (ROOT/f"cohort{c}.holo").read_bytes()
        check(sha256(raw).hexdigest()==address,"Input drift")
        obj = json.loads(raw)
        loan = obj["restoration"]
        check(loan["restored"] and loan["pre_hash"]==loan["post_hash"],"Not restored")
        data = obj["geometry"]["coordinates"]
        check(data["cohort"]==c and data["sources"]=={
            f:sha256((ROOT/f).read_bytes()).hexdigest() for f in ("worlds.py","tiny.py","challenge.py")
        },"Changed population")
        cases = []
        for i,(task,entry) in enumerate(zip(draws(c),data["rows"],strict=True)):
            truth = expected(c,i,task,entry)
            cases.append((entry,truth))
            detail.append(truth)
        cohorts.append(cases)
    metrics = summaries(cohorts)
    print("Independent",metrics["curves"]["65536"],flush=True)
    print("All",metrics["all"],flush=True)
    print("Intervals",metrics["intervals"],"useful",metrics["useful"],flush=True)
    print("Calibration",metrics["calibration"],flush=True)
    body = dict(inputs=[pin,other],metrics=metrics,audit=detail)
    raw = (json.dumps(body,sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"scores.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw,"Audit drift")
    print("scores.json",sha256(raw).hexdigest(),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
