"""Reconstruct lower worlds independently and grade all signed decisions, controls and costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from math import ceil
from random import Random
from flint import arb,ctx

from audit257 import audit,factors
from atlas256 import split,EPS
from grade254 import load,check
from major259 import BASE
from peel227 import encoded,digest,save,mode,lock,need

SOURCE = ("grade259.py","clock259.json","short259.json","audit259.json","sealed259.json",
          "thin258.json","outer257.json","audit257.py","major259.py","atlas256.py")


def known(seed):
    # Reference enumeration independent of the observer and packet module.
    rng = Random(seed)
    return {p:F(rng.randrange(-6,7)-rng.randrange(-6,7),5) for p in sorted(split())}


def run():
    ctx.prec,ctx.threads = 144,1
    prices,short,direct,sealed,old,lower = map(load,SOURCE[1:7])
    for doc in (prices,short,direct,sealed):
        check(doc["inputs"])
    ticks = sealed["ticks"]
    rng = Random(259003)
    rows = {}
    counts = Counter()
    failures = []
    atoms = factors()
    def grade(case,truth):
        return [int(v-truth*ticks) for v in case]
    def tally(key,kind,errors):
        counts[kind] += len(errors)
        for i,x in enumerate(errors):
            if abs(x)>EPS*ticks:
                failures.append([key,kind,i,x])
    for p,z in sorted(split().items()):
        if 5*p<=4624:
            continue
        q = str(p)
        truth = F(30001 if rng.randrange(2) else -30001,1000000)
        r = sealed["rows"][q]
        offer = prices["rows"][q]
        a = lower["rows"][q]
        b,common = audit(z,a["doubled"],atoms,True)
        past = old["rows"][q]
        need(b==a["lower"]==offer["depth"]==r["depth"] and
             r["one_less"]=="abstain" and past["required"]==offer["old"],"Lower match")
        k = short["rows"].get(q,{}).get("use")
        route = "base" if not offer["side"] else "reuse" if k else "peak"
        sites = offer["readings"] if route=="peak" else 10240
        need(r["route"]==route and r["sites"]==sites,"Payment")
        horizon = F(87*10239,100)
        prior = F(past["multiplier"])*BASE/2**b
        cap = prior
        if offer["side"]:
            alt = direct["rows"][q]
            need(offer["cap"]<=EPS*prices["unit"] and
                 all(v["cap"]<=EPS*direct["unit"] for v in alt.values()),"Upper")
            if k:
                cap = F(short["rows"][q]["options"][str(k)]["cap"],short["unit"])
            else:
                cap = F(offer["cap"],prices["unit"])
                time = (2*offer["side"]-2)*2*arb.pi()/(arb(p)/5).log()
                if time>arb(890793)/100:
                    horizon = F(int((time*100).upper().ceil().unique_fmpz()),100)
        need(cap<=EPS and (prior<=EPS)==(route=="base"),"Coverage")
        err = grade(r["new"],truth)
        control = grade(r["old"],truth)
        tally(q,"mixed",err)
        tally(q,"original",control)
        counts[route] += 1
        record = dict(target=int(truth*ticks),error=err,original=control,depth=b,
                      route=route,sites=sites,time_hundredths=int(horizon*100),
                      precision_units=b*sites,old_units=offer["old"]*10240,
                      cap=ceil(cap*ticks),old_cap=ceil(prior*ticks),
                      common_log_upper=str(common))
        if r.get("plain"):
            record["plain"] = grade(r["plain"],truth)
            tally(q,"plain",record["plain"])
        rows[p] = record
    v,w = known(259001),known(259002)
    trials = []
    for case in sealed["short"]:
        for p in (4001,4481):
            q = str(p)
            # Conjugation flips both the numerator and the anchor.
            truth = [v[p],v[p],w[p],v[p],v[p],-F(30001,1000000),F(30001,1000000)]
            errors = {}
            for key in ("old","new"):
                e = [int(x-y*ticks) for x,y in zip(case[key][q],truth,strict=True)]
                need(e[0]==e[1],"Relative orientation")
                tally([case["attack"],p],"stress_"+key,e)
                errors[key] = e
            need(case["anchor"][3]<2501*ticks//1000<=case["anchor"][4],"Branch")
            trials.append(dict(attack=case["attack"],p=p,**errors))
    need(len(rows)==233 and set(short["rows"])==set(direct["rows"]),"Coverage")
    at27 = [p for p,r in rows.items() if r["depth"]>27]
    print(counts,at27,Counter(f[1] for f in failures))
    for s in ("error","original"):
        print(s,max(abs(x) for r in rows.values() for x in r[s])/ticks)
    for s in ("new","old"):
        print(s,max(abs(x) for r in trials for x in r[s])/ticks)
    return dict(ticks=ticks,counts=dict(counts),rows=rows,stress=trials,
                failures=failures,abstain27=at27)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("grade259.json",encoded(dict(inputs=src,**run())),write)
