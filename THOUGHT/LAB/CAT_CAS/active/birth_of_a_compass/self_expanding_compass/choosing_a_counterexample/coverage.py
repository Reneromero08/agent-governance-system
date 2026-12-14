"""Audit all diagnostic responses after freezing the learned statistic and the request sequence.

FRAME: readout
OFF-FRAME: compare frozen responses with exact directed flow and closure
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from collections import Counter
import json
import sys

from committee import (FAMILY,HYPOTHESES,ROOT,check,development,inspect,open_record,
                       proposals,rank_key,save,seal,summary)

PIN = "fc223e496fb167f9cbc7cc1225cd1e446069e28e64ef1bc5fb3b9c38f065fada"


def committed():
    raw = (ROOT/"committee.holo").read_bytes()
    body = open_record(raw,PIN,FAMILY)
    check(raw==seal(body),"Altered committee")
    return body


def main(mode):
    check(mode in ("record","check"),"Bad mode")
    body = committed()
    table = list(map(tuple,body["table"]))
    actual = body["arms"]["learned"]
    old = tuple(body["previous"][-1])
    still = set(table)
    costs = Counter()
    useful = 0
    failed = Counter()
    masks = []
    budget = len(actual["requests"])
    equal = [i for i,x in enumerate(body["model"]["candidates"]) if x==0]
    comparisons = {i:[] for i in equal}
    arms = {i:set(table) for i in equal}
    for k,g in enumerate(development()):
        options,spent = proposals(g,table,body["search"])
        costs.update(spent)
        bad = set()
        for marks,members in options.items():
            costs.update(vetoes=1)
            if inspect(g,marks)[0]!="closed":
                bad.update(members)
        still -= bad
        useful += bool(bad)
        failed.update(bad)
        masks.append(hex(sum(1<<j for j,p in enumerate(table) if p in bad)))
        for i in equal:
            if len(comparisons[i])>=budget:
                continue
            values = {summary(g,marks,HYPOTHESES[i]) for marks,members in options.items()
                      if arms[i].intersection(members)}
            if len(values)>1:
                comparisons[i].append(k)
                arms[i] -= bad
    alts = [dict(h=i,queries=comparisons[i],size=len(arms[i]),prior_out=old not in arms[i],
                 choice=min(arms[i],key=rank_key) if arms[i] else None) for i in equal]
    result = dict(input=PIN,exhaustive_work=dict(costs),informative=useful,survivors=sorted(still),
                  masks=masks,incumbent_failures=failed[old],chosen_failures=failed[tuple(actual["choice"])],
                  exact_elimination=still==set(map(tuple,actual["live"])),alternatives=alts)
    print("exhaustive",costs,"informative",useful,"misses",result["incumbent_failures"],
          result["chosen_failures"],result["exact_elimination"],"tied statistics",len(equal))
    save("coverage.json",(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n").encode(),
         mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
