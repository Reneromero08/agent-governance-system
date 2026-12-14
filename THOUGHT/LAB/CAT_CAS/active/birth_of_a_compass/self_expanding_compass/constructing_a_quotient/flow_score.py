"""Verify the anchor and every replacement with independent flow accounting.

FRAME: readout
OFF-FRAME: separate scalar verification and control evaluations only
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from collections import Counter
import json
import sys

from flow_proposals import (HERE,KIND,check,digest,fresh,ident,open_record,package,save,trials)
from remember_relation import STUDY,KIND as TRAIN,study
from balance import exact


def valid(g,x,value):
    n,edges = g
    ledger = [0]*n
    for (a,b),mark in zip(edges,x,strict=True):
        check(mark in (0,1),"Bad mark")
        ledger[a] += mark
        ledger[b] -= mark
    return ledger==[value]+[0]*(n-2)+[-value]


def main(mode,pin):
    check(mode in ("record","check"),"Bad mode")
    raw = (HERE/"flow.holo").read_bytes()
    data = open_record(raw,pin,KIND)
    chosen,former = study()
    prior = open_record((HERE/"substitutions.holo").read_bytes(),STUDY,TRAIN)
    check(raw==package(KIND,data,"predict_substitutability") and data["selected"]==chosen and
          data["source"]==digest((HERE/"flow_proposals.py").read_bytes()),"Changed plans")
    hits = {k:0 for k in prior["tied"]}
    totals = Counter()
    for i,(g,row) in enumerate(zip(fresh(),data["rows"],strict=True)):
        value = exact(g)[0]
        a = tuple(row["anchor"])
        check(row["instance"]==ident(g) and valid(g,a,value),"Untrusted anchor")
        totals["networks"] += 1
        for (tag,x),test in zip(trials(a,377023+i),row["outputs"],strict=True):
            truth = valid(g,x,value)
            check(test["tag"]==tag and test["selected"]==(chosen in test["accept"]),"Wrong arm")
            for k in hits:
                hits[k] += int((k in test["accept"])==truth)
            totals.update(tests=1,correct=int(test["selected"]==truth),legal=int(truth),
                          raw=int((x==a)==truth),unchanged=int(x==a),trivial_rejection=int(not truth))
    result = dict(plans=pin,chosen=chosen,former=former,counts=dict(totals),tied=hits,
                  unanimity={p:v["live"] for p,v in prior["controls"].items()})
    print(totals,former,hits[former],chosen,hits[chosen],flush=True)
    save("flow.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
