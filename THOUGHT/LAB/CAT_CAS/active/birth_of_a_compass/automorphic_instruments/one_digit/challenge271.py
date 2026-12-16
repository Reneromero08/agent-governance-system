"""Challenge a catalogue match using one extra angular log with the same reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from itertools import product
from grade254 import load
from grade271 import target
from compass271 import U,PER
from peel227 import need,mode,encoded,save


def overlap(prediction,observations,mult):
    # A common reference error must work for every observed contrast.
    p=PER*mult
    lo,hi=-p,p
    for (a,b),(x,y) in zip(prediction,observations,strict=True):
        lo=max(lo,x-b*mult-p)
        hi=min(hi,y-a*mult+p)
    return lo<=hi


def run():
    c=load("compass271.json")
    f=load("arcs271.json")
    need(c["selected"]==3 and f["unit"]%U==0,"Reader")
    rows=load("tight271.json")["rows"]
    mult=f["unit"]//U
    # ID 4 has a narrower separate estimate of the second contrast.
    # Keep the original common calibration enclosures for all IDs.
    outcomes={}
    for name,idx in (("same",[0]),("test13",[0,2]),("test10",[0,1]),("both",[0,1,2])):
        model=[([r["contrasts"]["8_7"][i] for i in idx],target(r)) for r in rows]
        # Every in-family point plus legal errors remains accepted by
        # construction. Check all endpoints and shared noise corners.
        cases=0
        for boxes,t in model:
            for values in product(*boxes):
                for gain,*others in product((-PER,PER),repeat=1+len(idx)):
                    obs=[[x+gain-y]*2 for x,y in zip(values,others,strict=True)]
                    need({v for pp,v in model if overlap(pp,obs,1)}=={t},"Calibration escape")
                    cases+=1
        tally=dict(correct=[],wrong=[],refused=[],uncertain=[])
        for r in f["rows"][8:]:
            obs=[r["spatial8"][i] for i in idx]
            possible=[(b,t) for b,t in model if overlap(b,obs,mult)]
            # Acceptance by one fixed box at every corner extends to the
            # whole observed rectangle by convexity of the constraints.
            certain={t for b,t in possible if all(overlap(b,[[v,v] for v in point],mult)
                                                 for point in product(*obs))}
            if not possible:
                key="refused"
            elif len(certain)==1 and certain=={t for b,t in possible}:
                key="correct" if target(r) in certain else "wrong"
            else:
                key="uncertain"
            tally[key].append(r["id"])
        need(sum(map(len,tally.values()))==64,"Outside population")
        outcomes[name]=dict(tally=tally,checked=cases)
    for key in ("correct","wrong","refused"):
        need(outcomes["same"]["tally"][key]==c["outside"][key],"Changed baseline")
    return outcomes


if __name__=="__main__":
    result=run()
    for k,t in result.items():
        print(k,t["checked"],{z:len(a) for z,a in t["tally"].items()},t["tally"]["wrong"])
    save("challenge271.json",encoded(result),mode())
