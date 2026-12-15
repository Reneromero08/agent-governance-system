"""Choose before reading and separate impossible, open and over-budget requests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh guard259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
import numpy as np
from grade254 import load
from guard258 import quote
from observer258 import plan,decode,IDS
from observer259 import base,compact,extra_bank,peak
from peel227 import save,lock,need,encoded,digest,mode

SOURCE = ("guard259.py","guard258.py","guard258.json","clock259.json","short259.json",
          "observer259.py","observer258.py","thin258.json","run258.py","sealed259.json",
          "sample259.py","grade259.json","audit259.json")


def compile_menu():
    old = load("guard258.json")
    clocks = load("clock259.json")["rows"]
    reuse = load("short259.json")["rows"]
    entries = {}
    for key,(lo,hi) in old["menu"].items():
        p = int(key)
        r = dict(lo=lo,base=hi,short=hi,minimum=hi)
        if key in clocks:
            bid = clocks[key]
            need(lo==bid["depth"] and hi==bid["old"],"Price tables disagree")
            r.update(minimum=lo)
            if lo<hi:
                k = reuse[key]["use"]
                if k:
                    r.update(power=k,short=lo)
                else:
                    r.update(peak={x:bid[x] for x in ("side","gain","window")})
        entries[p] = r
    return entries


def preflight(menu,requested,b,allow_long=False):
    # quote() distinguishes missing information from an open depth.
    # A disabled clock is a separate operational refusal.
    costs = {p:[r["lo"],r["minimum"]] for p,r in menu.items()}
    r = quote(costs,requested,b)
    r["long_disabled"] = []
    paths = {}
    schedule = []
    for p in r["covered"]:
        price = menu[p]
        if b>=price["base"]:
            paths[p] = "original"
        elif b>=price["short"]:
            paths[p] = "reuse"
        elif allow_long:
            paths[p] = "peak"
            schedule.append((p,1,2*price["peak"]["side"]-1,b))
        else:
            r["long_disabled"].append(p)
    r["covered"] = list(paths)
    if paths:
        schedule.insert(0,(0,0,10240,b))
    sites = sum(stop-start for key,start,stop,_ in schedule)
    return dict(status=r,paths=paths,schedule=schedule,sites=sites,precision_units=b*sites)


def answer(design,menu,requested,b,acquire,allow_long=False):
    order = preflight(menu,requested,b,allow_long)
    if not order["sites"]:
        return order,{}
    bank = plan(design)
    raw = acquire(*order["schedule"][0])
    need(raw.shape==(10240,1),"Single packet")
    fit = base(bank,raw)
    pairs = decode(fit[0][IDS])[0]
    result = {}
    for p,path in order["paths"].items():
        if path=="original":
            result[p] = tuple(map(float,pairs[p][:,0])) if p in pairs else float(fit[2][p][0])
        elif path=="reuse":
            result[p] = float(compact(p,menu[p]["power"],fit,bank,design["L"])[0])
    for p,start,stop,depth in order["schedule"][1:]:
        paid = acquire(p,start,stop,depth)
        bid = menu[p]["peak"]
        est,_ = peak(p,bid,extra_bank(p,bid["side"]),fit,paid)
        result[p] = float(est[0])
    need(set(result)==set(order["paths"]),"Completion")
    return order,result


def run():
    menu = compile_menu()
    design = load("thin258.json")["design"]
    task = sorted(menu)
    table = {}
    for b in range(35):
        both = []
        for more in (False,True):
            plan0 = preflight(menu,task,b,more)
            r = plan0["status"]
            need(sorted(sum(r.values(),[]))==task,"Partition")
            both.append(dict(counts={k:len(v) for k,v in r.items()},sites=plan0["sites"]))
        table[b] = both
    widths = Counter(v["minimum"]-v["lo"] for p,v in menu.items() if p!=5)
    need(widths=={0:251,1:54,2:1},"Widths")
    def never(*args):
        raise ValueError("Read while abstaining")
    for p in task:
        if 5*p>4624:
            order,_ = answer(design,menu,[p],menu[p]["lo"]-1,never,True)
            need(order["status"]["obstructed"]==[p],"Lower price")
    for p,b,k in ((101,12,"open"),(2837,24,"long_disabled"),(3701,27,"obstructed")):
        order,_ = answer(design,menu,[p],b,never)
        need(order["status"][k]==[p],"Veto")
    calls = []
    def replay(key,start,stop,b):
        from run258 import generate_packet,AT,BASE
        calls.append([key,start,stop,b])
        packet = generate_packet(stop)[:,5:6].copy()
        carrier = plan(design)[0][:,AT[3665]]
        packet[:,0] += np.where(carrier>=0,1,-1)*(int(BASE*10**18/2**b)-1)
        return packet
    order,values = answer(design,menu,task,27,replay)
    need(calls==[[0,0,10240,27]] and len(values)==305,"One packet")
    for p,val in values.items():
        truth = (2,-2) if p==5 else (0,0) if p*5<=4624 else (0,)
        data = val if isinstance(val,tuple) else (val,)
        need(max(abs(x-y) for x,y in zip(data,truth,strict=True))<=.03,"Depth 27")
    def real(key,start,stop,b):
        from sample259 import mixed,expansion,challenge,ticks,render
        z = expansion([mixed()]).astype(float)
        if key:
            y = render(extra_bank(key,(stop+1)//2),z)
        else:
            A,B = plan(design)[:2]
            u,v = A@z,B@z
            y = np.log1p(2*u+u*u+v*v)/2
        return challenge(ticks(y[start:stop]),b,start)[:,1:2].copy()
    test,v = answer(design,menu,[937],17,real,True)
    ref = load("sealed259.json")["rows"]["937"]
    need(abs(v[937]-ref["new"][1]/10**12)<1e-8 and test["sites"]==26622,"Paid replay")
    print(widths,table[27],test["schedule"])
    return dict(menu=menu,widths=widths,table=table,refused=order["status"]["obstructed"],
                depth27=calls,paid=test["schedule"])


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("guard259.json",encoded(dict(inputs=src,**run())),write)
