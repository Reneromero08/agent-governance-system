"""Validate every mark, explanation and free-vertex implication independently.

FRAME: readout
OFF-FRAME: independent scalar scoring only after proposal freeze
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from collections import Counter,defaultdict
import json
import sys

from balance import enumerate_cuts,exact,validate
from exercise import KIND,ROOT,check,digest,evidence,ident,open_record,save
from populations import transfer
from replay import FIRST,SECOND,OFFERS

ARMS = ("earlier","initial","fewest","restarts","short","current")


def corrupt(fn):
    try:
        fn()
    except ValueError:
        return 1
    raise ValueError("Accepted tampering")


def main(mode):
    check(mode in ("record","check"),"Bad command")
    raw = (ROOT/"offers.holo").read_bytes()
    body = open_record(raw,OFFERS,KIND)
    check(raw==evidence(body) and body["parent"]==SECOND and body["earlier"]==FIRST and
          body["planner"]==digest((ROOT/"exercise.py").read_bytes()),"Wrong packet")
    rejections = corrupt(lambda: open_record(raw+b" ",OFFERS,KIND))
    counts = defaultdict(Counter)
    work = defaultdict(Counter)
    signatures = []
    failures = []
    examples = {}
    seen = set()
    for i,((label,g),row) in enumerate(zip(transfer(),body["records"],strict=True)):
        n,arcs = g
        check(row["kind"]==label and row["graph"]==ident(g) and
              set(row["arms"])==set(ARMS),"Population mismatch")
        target = exact(g)
        value,(lo,hi,implied) = target
        if n==7:
            check(target==enumerate_cuts(g),"Enumeration mismatch")
        signatures.append(ident(target))
        hits = {name:int(validate(g,row["arms"][name],target)) for name in ARMS}
        current = row["arms"]["current"]
        if i==0:
            rejections += corrupt(lambda: validate(g,["closed",lo,hex(1<<len(arcs))],target))
            rejections += corrupt(lambda: validate(g,["closed",lo+1,current[2]],target))
        gain = hits["current"]-hits["earlier"]
        abstention = current[0] if not hits["current"] else "answered"
        event = dict(cases=1,**hits,exact=1,ambiguous=int(lo!=hi),zero=int(value==0),
                     linked=int(any(z.bit_count()>1 for z in implied)),gain=int(gain>0),
                     loss=int(gain<0),open=int(abstention=="open"),
                     imbalance=int(abstention=="conservation"))
        labels = ["all",label,"atlas_both" if n==7 else "large",
                  "repeated" if len(arcs)!=len(set(arcs)) else "simple",
                  "nonzero" if value else "zero"]
        if g not in seen:
            labels.append("distinct")
        seen.add(g)
        for group in labels:
            counts[group].update(event)
            work[group].update(dict(row["cost"],records=len(arcs)))
        if abstention!="answered":
            failures.append(i)
        for category,flag in (("gain",gain>0),("loss",gain<0),("abstain",abstention!="answered"),
                              ("long",hits["current"] and not hits["short"])):
            if flag and category not in examples:
                examples[category] = dict(index=i,input=g,marks=current,exact=value)
    result = dict(offers=OFFERS,integrity=rejections,counts=dict(counts),work=dict(work),
                  first_examples=examples,failure_indices=failures,answer_digest=ident(signatures))
    print("all",counts["all"],"unique",len(seen),"integrity",rejections,flush=True)
    save("scores.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
