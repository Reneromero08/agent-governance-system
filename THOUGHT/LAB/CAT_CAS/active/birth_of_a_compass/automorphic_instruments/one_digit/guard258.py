"""Refuse a proven collision separately from a gap between sufficient and necessary depth.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh guard258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
import json
import numpy as np

from observer258 import observe,plan
from peel227 import need,save,lock,mode,digest,encoded
from thin258 import BASE,EPS


def quote(menu,requested,b):
    # Pure preflight. Each entry is a public (necessary,sufficient)
    # depth bracket. No data, witness choices, labels or test indices.
    need(0<=b<=34 and type(b) is int,"Depth")
    requests = list(requested)
    need(len(requests)==len(set(requests)) and requests,"Task")
    result = {"covered":[],"obstructed":[],"open":[]}
    for p in requests:
        lo,hi = menu[p]
        need(0<=lo<=hi,"Price interval")
        name = "covered" if b>=hi else "obstructed" if b<lo else "open"
        result[name].append(p)
    return result


def answer(design,menu,requested,b,acquire):
    # Inner keys return ordered pairs. Outer keys return differences only.
    # Caller asserts the fixed sensor contract, gain, order and orientation.
    status = quote(menu,requested,b)
    covered = set(status["covered"])
    cost = design["sites"] if covered else 0
    values = {}
    if covered:
        # The stopping time for depth 34 covers every cheaper depth.
        packet = acquire(cost,b)
        need(packet.shape==(cost,1),"One column at the paid depth")
        raw = observe(plan(design),packet,design["rounds"]["34"])
        for p in covered:
            values[p] = (tuple(map(float,raw[0][p][:,0])) if p*5<=4624
                         else float(raw[1][p][0]))
    return dict(status=status,sites=cost,extra_bits=b*cost,values=values)


def read(name):
    return json.loads(lock(name+".json"))


def run():
    # Compile public prices from the prior adversarial witnesses. The
    # decision functions above do not receive the worlds behind them.
    a = read("thin258")
    costs = {**read("limits257")["rows"],**read("outer257")["rows"]}
    menu = {}
    for i,v in a["rows"].items():
        lo = costs[i]["lower"] if i in costs else 0
        hi = v["required"]
        err = F(v["multiplier"])*BASE/2**hi
        need(err<=EPS and (hi==0 or err*2>EPS),"Upper depth")
        menu[int(i)] = [lo,hi]
    task = sorted(menu)
    widths = Counter(hi-lo for p,(lo,hi) in menu.items() if p!=5)
    need(widths=={0:110,1:195,2:1} and menu[101]==[11,13],"Price gaps")
    counts = []
    for b in range(35):
        r = quote(menu,task,b)
        need(sorted(sum(r.values(),[]))==task,"Routing")
        counts.append({k:len(v) for k,v in r.items()})
    def never(n,b):
        raise ValueError("Read during refusal")
    def veto(p,b,why):
        a0 = answer(a["design"],menu,[p],b,never)
        need(a0["sites"]==0 and not a0["values"] and
             a0["status"][why]==[p],"Refusal")
    for p in read("midpoint258")["tapes"]:
        veto(p["prime"],p["depth"],"obstructed")
    for b in (11,12):
        veto(101,b,"open")
    # Same b=27 signed stress packet as the original positive 3701 case.
    # Only call acquire after deciding which answers to release.
    hits = []
    def acquire(n,b):
        from run258 import generate_packet,AT
        hits.append([n,b])
        y = generate_packet(n)[:,5:6].copy()
        carrier = plan(a["design"])[0][:,AT[3665]]
        y[:,0] += np.where(carrier>=0,1,-1)*(int(BASE*10**18/2**b)-1)
        return y
    selection = answer(a["design"],menu,task,27,acquire)
    need(hits==[[10240,27]] and len(selection["values"])==303,"Packet cost")
    r = selection["status"]
    need(r["obstructed"]==[3701,3853] and r["open"]==[4001,4481],"Selective refusal")
    # Check retained outputs against this known test fixture only afterwards.
    for p,val in selection["values"].items():
        truth = (2,-2) if p==5 else (0,0) if p*5<=4624 else (0,)
        measured = val if isinstance(val,tuple) else (val,)
        need(max(abs(y-x) for y,x in zip(measured,truth,strict=True))<=.03,"Test read")
    print(widths,counts[27],counts[31],hits)
    return dict(menu=menu,counts=counts,widths=widths,refused=[r["obstructed"],r["open"]],
                sites=selection["sites"],additional=selection["extra_bits"],
                covered=len(selection["values"]))


if __name__=="__main__":
    write = mode()
    names = ("guard258.py","observer258.py","thin258.json","limits257.json","outer257.json",
             "midpoint258.json","audit257.json","run258.py","thin258.py")
    src = {f:digest(lock(f)) for f in names}
    save("guard258.json",encoded(dict(inputs=src,**run())),write)
