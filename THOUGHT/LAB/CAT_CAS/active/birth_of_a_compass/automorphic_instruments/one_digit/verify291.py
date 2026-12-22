"""Open synthetic spatial boxes only after the comparison schedule is sealed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify291.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn relative invariants before seeing any collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: fixed catalogue with synthetic calibration and spatial intervals
"""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

from design282 import check, pin, save
from propose291 import PLAN, GAS, SLOTS, forecast, catalog, tasks
from verify290 import PINS, mask, decode
from audit289 import unpack, relation
from exchange289 import common

SEALED = "ab980bf854b733da41baf48333515096e2ef05c04a7a6bc0cb3215cce78c4692"


def read(name):
    return json.loads(Path(name).read_bytes())


def spatial(a,b,scale,part):
    # Exact integer enclosure. Include zero for a square spanning zero.
    q = 100*scale
    boxes = [[(100-part)*l+part*h for l,h in zip(u["box"],v["box"],strict=True)]
             for u,v in zip(a,b,strict=True)]
    out = []
    for k,(i,j) in enumerate(SLOTS):
        ps = [l*r for l in boxes[i] for r in boxes[j]]
        if i==j and boxes[i][0]<=0<=boxes[i][1]:
            ps.append(0)
        x,y = boxes[3+2*k:5+2*k]
        u,v = [(l+r+q*(i==j))*q for l,r in zip(x,y,strict=True)]
        out.append((u-2*max(ps),v-2*min(ps)))
    check(all(l<=h for l,h in out),"box order")
    if part==1:
        check(out==decode(a,b,scale),"decoder mismatch")
    return out


def word(boxes,op):
    i,j = op
    return mask(boxes)+64*(boxes[i][0]>boxes[j][1])


def replay(obs,p,old):
    keys = list(map(tuple,p["public"]))
    check([r["pair"] for r in obs]==p["pairs"] and [r["key"] for r in obs]==keys,"context")
    supports = [set() for r in obs]
    for view in p["views"].values():
        for s,v in zip(supports,unpack(view,len(keys),722),strict=True):
            s.update(v)
    check(common(keys,supports)==old["labels"],"prior")
    frozen = [s.copy() for s in supports]
    targets = [(i,j) for i,j,_,_,valid,_ in old["distinctions"] if valid]
    result = {"targets":len(targets)}
    for name,words in [
        ("bare",[r["mask"] for r in obs]),
        ("tag",[r["mask"]+64 for r in obs]),
        ("policy",[r["word"] for r in obs]),
        ("fixed",[word(r["boxes"],(0,2)) for r in obs])]:
        table = [s|{w} for s,w in zip(supports,words,strict=True)]
        labels = common(keys,table)
        check(labels==relation(keys,table)[1],"closure")
        result[name] = [[obs[i]["pair"],obs[j]["pair"]] for i,j in targets if labels[i]==labels[j]]
    check(supports==frozen,"support restoration")
    return result


def score(obs):
    def loss(letters):
        hist = Counter((r["key"],w) for r,w in zip(obs,letters,strict=True))
        return sum(n*(n-1) for n in hist.values())
    groups = Counter((r["key"],r["mask"]) for r in obs)
    # Even a hypothetical label which knows the truth has this many rivals.
    floor = sum((n//2)*(n//2-1)+((n+1)//2)*((n+1)//2-1) for n in groups.values())
    fixed = {str(i)+str(j):loss([word(r["boxes"],(i,j)) for r in obs])
             for i,j in permutations(range(6),2)}
    arms = dict(balance=loss([r["plain"] for r in obs]),sham=loss([r["sham"] for r in obs]),
                fixed=min(fixed.values()))
    proposed = loss([r["word"] for r in obs])
    n = len(obs)
    count = sum(r["errors"] for r in obs)
    check(floor<=min(proposed,*arms.values()),"bit floor")
    summary = dict(n=n,ordered=proposed,arms=arms,all_fixed=fixed,
                   bare=loss([r["mask"] for r in obs]),floor=floor,errors=count,
                   overlap=sum(r["overlap"] for r in obs),
                   changed=sum(r["word"]!=r["plain"] for r in obs))
    def arm(value,learn):
        return dict(value=value/n,costs=dict(extra_bits=1,gas_means=108,spatial_boxes=540,
                    calibration_vectors=3645 if learn else 0,policies_per_context=30))
    row = dict(candidate=arm(proposed,True),baseline=arm(min(arms.values()),False),
               signal=max(0,arms["sham"]-proposed)/n,noise=count,valid=count==0,uncertainty=0)
    return summary,row


def run():
    check(pin("sealed291.json")==SEALED and all(pin(k)==v for k,v in PINS.items()),"archives")
    sealed = read("sealed291.json")
    check(pin(PLAN)==sealed["plan"] and pin(GAS)==sealed["gas"],"binding")
    source = read("spatial290.json")
    scale = source["scale"]
    rows = [r["channels"] for r in source["rows"]]
    mu = catalog()
    results = dict(seal=SEALED,inputs=PINS,denominator=2*(100*scale)**2,panels=[])
    data = dict(plan_sha256=pin(PLAN),trials=["calibrate_once"],rows={})
    for t,(panel,requested) in enumerate(zip(sealed["panels"],tasks(),strict=True)):
        check(list(map(tuple,panel["pairs"]))==requested,"task")
        lookup = {tuple(r["k"]):r for r in panel["schedules"]}
        obs = []
        for pair in panel["pairs"]:
            a,b = pair
            k,x = forecast(mu,a,b)
            s = lookup[k]
            i,j = s["op"]
            z = spatial(rows[a],rows[b],scale,1 if t<2 else 3)
            w = word(z,(i,j))
            errors = int(s["reversed_change"])+int(w>=64 and x[i]<=x[j])
            errors += sum((l>0 and v<=0) or (h<0 and v>=0) for (l,h),v in zip(z,x,strict=True))
            obs.append(dict(pair=pair,key=k,boxes=z,mask=mask(z),op=[i,j],word=w,errors=errors,
                            overlap=z[i][0]<=z[j][1] and z[j][0]<=z[i][1],
                            plain=word(z,s["plain"]),sham=word(z,((i+1)%6,(j+1)%6))))
        if t<2:
            summary = replay(obs,read("cross289.json")["panels"][t],read("audit289.json")["panels"][t])
        else:
            summary,row = score(obs)
            data["rows"][read(PLAN)["holdouts"][t-2]] = row
        results["panels"].append(dict(summary=summary,observations=obs))
        print(summary)
    save("grade291.json",results)
    save("pairs291.json",data)


if __name__=="__main__":
    run()
