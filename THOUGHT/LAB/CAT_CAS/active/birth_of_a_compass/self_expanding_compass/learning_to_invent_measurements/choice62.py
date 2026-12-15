"""Post-grade diagnostic. Select an instrument from pre-answer plans only.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, already scored 19-site wirings, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B choice62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from collections import Counter
from itertools import combinations
import sys
from source62 import require,fetch,seal,hashes
from transfer62 import N,M,input_files,topology,task,simulate,encode

FORECAST = "1e7f404c03daf7d5f073590bc6a2ac536fe06295e59f07f8172c6b43e2d03df7"


def run(mode):
    plans,key = fetch("forecast62")
    require(key==FORECAST and plans["inputs"]==input_files(),"drift")
    gen = topology()
    rows = []
    totals = {}
    for i,(y,h,options) in enumerate(plans["rows"]):
        # No access to the grader or a reply when selecting. All trees
        # and both sets of planning costs already exist in the packet.
        strategies = {"switch":("learn","five"),"fixed":("fixed","five"),
                      "reverse":("five","learn"),
                      "count":(("learn",) if h<=36 else ("five",))}
        choices = {a:next((name for name in order if options[name][2] is not None),None)
                   for a,order in strategies.items()}
        wire,bits,W = task(gen,i)
        require(y==bits and h==len(W),"opening")
        legal = {encode(s) for s in combinations(range(N),3)}-set(wire)
        for a,name in choices.items():
            c = totals.setdefault(a,Counter())
            c.update(n=1,opened=M,solved=int(bool(name)))
            if name:
                binary = name=="five"
                bill = simulate(options[name][2],W,{w:w for w in W},legal,
                                "binary" if binary else "relative",5 if binary else 4)
                require(bill["won"]==h,"wrong")
                c.update(bill)
                c.update(sign=int(binary),phase=int(not binary))
        rows.append(choices)
    print(totals,flush=True)
    seal("choice62",dict(source=key,files=hashes("choice62.py"),totals=totals,choices=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
