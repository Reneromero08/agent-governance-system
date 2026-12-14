"""Measure the sealed decisions under a separate residual construction and score all abstentions.

FRAME: readout
OFF-FRAME: compare frozen responses with exact directed flow and closure
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from collections import Counter,defaultdict
import json
import sys

from predict_new import KIND,ROOT,check,digest,ident,open_record,save,seal,transfer
from balance import enumerate_cuts,exact,validate
from choosing_a_counterexample.revisit import STUDENT


def reject(call):
    try:
        call()
    except ValueError:
        return 1
    raise ValueError("Accepted invalid evidence")


def main(mode,pin):
    check(mode in ("record","check"),"Unknown command")
    raw = (ROOT/"plans.holo").read_bytes()
    body = open_record(raw,pin,KIND)
    check(body["ancestor"]==STUDENT and raw==seal(body) and
          body["source"]==digest((ROOT/"predict_new.py").read_bytes()),"Different procedure")
    artifacts = reject(lambda: open_record(raw+b"\n",pin,KIND))
    counts = defaultdict(Counter)
    resources = defaultdict(Counter)
    seen = set()
    differences = []
    checked = []
    arms = {"student","rollback","initial","fewest","short"}
    for i,((label,g),row) in enumerate(zip(transfer(),body["rows"],strict=True)):
        check(row["key"]==ident(g) and row["label"]==label and
              set(row["answers"])==arms,"Population drift")
        n,arcs = g
        solution = exact(g)
        if n<=14:
            check(solution==enumerate_cuts(g),"Small cut mismatch")
        value,(must,possible,rel) = solution
        checked.append(ident(solution))
        passed = {k:int(validate(g,v,solution)) for k,v in row["answers"].items()}
        if i==0:
            artifacts += reject(lambda: validate(g,["closed",0,"0x0"],solution))
            artifacts += reject(lambda: validate(g,["open",None,hex(1<<len(arcs))],solution))
        change = passed["student"]-passed["rollback"]
        if change or not passed["student"]:
            differences.append(dict(index=i,kind=label,before=row["answers"]["rollback"][0],
                                    after=row["answers"]["student"][0]))
        event = dict(count=1,exact=1,enumerated=int(n<=14),zero=int(not value),
                     ambiguous=int(must!=possible),coupled=int(any(x.bit_count()>1 for x in rel)),
                     gain=int(change>0),loss=int(change<0),**passed)
        strata = ["all",label,"generated" if label.startswith("random_") else "named",
                  "positive" if value else "zero"]
        if g not in seen:
            strata.append("unique")
        seen.add(g)
        for name in strata:
            counts[name].update(event)
            effort = row["work"]
            resources[name].update({k:v for k,v in effort.items() if k!="longest"})
            resources[name]["longest"] = max(effort["longest"],resources[name]["longest"])
    result = dict(plans=pin,counts=dict(counts),resources=dict(resources),
                  exceptions=differences,integrity=artifacts,answers=ident(checked))
    for group in ("all","named","generated"):
        print(group,counts[group],resources[group],flush=True)
    save("scores.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
