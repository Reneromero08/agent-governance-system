"""Transfer sealed anonymous programs to all contrasts with an external gain layer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from hashlib import sha256
from math import lcm,prod
from pathlib import Path
import json

from design282 import check,pin,save
from design292 import SLOTS,rig,table
from propose291 import catalog
from verify290 import decode,PINS
from region292 import direct,constrained

GAINS = (2,5,11)
H = [GAINS[i]*GAINS[j] for i,j in SLOTS]
SEAL = "d5f06e786d6222acbc2d9d2614f221c3d5117ddf057250f8cc15ed20c32a2a24"


def calibrate(plan,d,sham=False):
    routes,slots,keys = rig(plan["seed"])
    design = plan["design"]
    check(plan["table"]==table(plan["seed"]),"wiring")
    check({keys[t] for t in design["stationary"]}=={3,4,5},"fixed knobs")
    def read(r,t):
        i,j = SLOTS[slots[t]]
        p = routes[r]
        return abs(d[p[i]]*d[p[j]])*GAINS[i]*GAINS[j]
    extra = [read(r,t) for r,t in design["purchases"]]
    pilot = [read(0,t) for t in range(6)]+(extra[::-1] if sham else extra)
    factors = [None]*6
    for k,powers in zip(slots,design["powers"],strict=True):
        center = prod(Q(v)**(-w) for v,w in zip(pilot,powers,strict=True))
        lo = center*prod(Q(1000+(1 if w>0 else -1),1000)**(-w) for w in powers)
        hi = center*prod(Q(1000-(1 if w>0 else -1),1000)**(-w) for w in powers)
        factors[k] = (lo,center,hi)
    return factors


def transfer(z,correction,noisy):
    # Multiply all six corrected intervals by one common positive denominator.
    den = lcm(*(q.denominator for triple in correction for q in triple))
    out = []
    for (l,h),(u,v,w) in zip(z,correction,strict=True):
        ends = [int(q*den)*x for q in ((u,w) if noisy else (v,)) for x in (l,h)]
        out.append((min(ends),max(ends)))
    return out


def order(vals):
    return direct([(x,x) for x in vals])


def run():
    check(pin("seal292.json")==SEAL and pin("spatial290.json")==PINS["spatial290.json"],"inputs")
    seal = json.loads(Path("seal292.json").read_bytes())
    check(all(pin(k)==v for k,v in seal["sources"].items()),"seal")
    data = json.loads(Path("spatial290.json").read_bytes())
    rows = [r["channels"] for r in data["rows"]]
    mu = catalog()
    def delta(a,b):
        return [u-v for u,v in zip(mu[a],mu[b])]
    pilot = delta(0,1)
    out = dict(seal=SEAL,spatial=pin("spatial290.json"),gas=pin("sealed286.json"),runs=[])
    for plan in seal["plans"]:
        f = calibrate(plan,pilot)
        broken = calibrate(plan,pilot,True)
        scale = H[0]*f[0][1]
        check(all(h*v==scale for h,(_,v,_) in zip(H,f)),"gain reconstruction")
        records = []
        for a,b in combinations(range(76),2):
            # Borrow the six covariance intervals. Return the original bytes.
            z = decode(rows[a],rows[b],data["scale"])
            digest = sha256(repr(z).encode()).digest()
            try:
                z[:] = [(l*h,u*h) for (l,u),h in zip(z,H)]
                answers = {}
                for name,noisy in (("exact",False),("bounded",True)):
                    boxes = transfer(z,f,noisy)
                    answers[name+"_box"] = direct(boxes)
                    answers[name+"_rank"] = constrained(boxes)
            finally:
                z[:] = [(l//h,u//h) for (l,u),h in zip(z,H)]
            check(sha256(repr(z).encode()).digest()==digest,"restoration")
            check((direct(z),constrained(z))==(answers["exact_box"],answers["exact_rank"]),"direct")
            d = delta(a,b)
            raw = [d[i]*d[j] for i,j in SLOTS]
            gained = [v*h for v,h in zip(raw,H)]
            corrected = [v*c[1] for v,c in zip(gained,f)]
            check(corrected==[v*scale for v in raw],"relative recovery")
            answers.update(ideal=order(corrected),unadjusted=order(gained),
                           swapped=order([v*c[1] for v,c in zip(gained,broken)]))
            truth = order(raw)
            check(truth!="?","strict")
            # Does the reference point itself lie in all six spatial boxes?
            inside = all(l<=198*v<=u for (l,u),v in zip(z,raw))
            records.append(dict(pair=[a,b],truth=truth,inside=inside,answers=answers))
        summary = {}
        for k in records[0]["answers"]:
            hist = Counter(r["truth"] for r in records if r["answers"][k]==r["truth"])
            counts = Counter(r["answers"][k] for r in records)
            summary[k] = dict(correct=sum(hist.values()),regions=len(hist),fewest=min(hist.values(),default=0),
                              abstain=counts["?"],empty=counts["empty"],
                              wrong=len(records)-sum(hist.values())-counts["?"]-counts["empty"])
        run = dict(seed=plan["seed"],summary=summary,records=records,
                   outside=sum(not r["inside"] for r in records),
                   factors=[[str(v) for v in t] for t in f])
        print(run["seed"],run["outside"],summary)
        out["runs"].append(run)
    save("orders292.json",out)


if __name__=="__main__":
    run()
