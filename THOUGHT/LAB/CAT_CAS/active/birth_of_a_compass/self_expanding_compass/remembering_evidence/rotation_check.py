"""Find families with identical ranking inputs and different diagnostic outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from hashlib import sha256
import json
import sys

from prior_menus import ROOT,check,compose,features,ident,initial,inspect,rotation,start
from ceiling import analyze


def run():
    raw = (ROOT/"missed.json").read_bytes()
    diagnostic = json.loads(raw)
    check(sha256((ROOT/"family.holo").read_bytes()).hexdigest()==diagnostic["source"],
          "Different search")
    program,state,worlds,trace = start()
    active = (1,state[1]) if program[1] else (0,initial()[0])
    cases = defaultdict(set)
    for (k,i,j,s),winners in diagnostic["decisive"]:
        check(winners==[0,1],"Other direction")
        cases[k,i,j].add(s)
    results = []
    for (k,i,j),hits in cases.items():
        probe = compose(worlds[k],i,j)
        reference = analyze(probe)
        seq = list(range(len(probe.decks)))
        descriptions = set()
        outcomes = []
        for s in seq:
            ob = inspect(rotation(probe,s))
            descriptions.add((features(ob,active),ob.old,ob.extra))
            _,wins,_ = reference(seq[s:]+seq[:s])
            check((s in hits)==(sum(wins)==1),"Result drift")
            outcomes.append(wins)
        check(len(descriptions)==1,"Changing ranking input")
        results.append(dict(action=[k,i,j],common=ident(next(iter(descriptions))),
                            decisions=outcomes,decisive=sorted(hits)))
    print("Products",len(results),"rotations",sum(len(r["decisions"]) for r in results),
          "split",sum(0<len(r["decisive"])<len(r["decisions"]) for r in results))
    return dict(source=sha256(raw).hexdigest(),classes=results)


if __name__=="__main__":
    check(sys.argv[1:] in (["record"],["check"]),"Use record or check")
    p = ROOT/"rotation.json"
    raw = json.dumps(run(),sort_keys=True,separators=(",",":"))+"\n"
    if sys.argv[1]=="record" and not p.exists():
        with p.open("x") as stream:
            stream.write(raw)
    check(p.read_text()==raw,"Changed rotation diagnostics")
