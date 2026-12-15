"""Check all locked answers, the charged outer code and the separate archived controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from random import Random
from math import prod
from fractions import Fraction as F
from atlas256 import split,EPS
from limits257 import BASE
from joint257 import send,receive
from grade254 import load,check
from peel227 import need,lock,digest,encoded,mode,save

SOURCES = ("grade258.py","sealed258.json","thin258.json","joint257.py","limits257.json",
           "outer257.json","settle257.json","grade254.py","atlas256.py")
T = 10**12


def labels():
    def random_pairs(seed):
        rng = Random(seed)
        target = {p:tuple(F(rng.randint(-6,6),5) for _ in range(2)) for p in split()}
        target[5] = (F(7,5),F(3,5)) if seed==258001 else (F(1,10),F(-1,10))
        return target
    a,b = map(random_pairs,(258001,258002))
    truth = [a,b,a]
    inner = load("limits257.json")["rows"]["733"]["worlds"]["common"]
    outer = load("outer257.json")["rows"]["3701"]["doubled"]
    for p,row in ((733,inner),(3701,outer)):
        for key in ("left","right"):
            u,v,x,y = map(F,row[key])
            pair = dict.fromkeys(a,(F(0),F(0)))
            pair[5] = (u,v)
            k = 1+(p==3701)
            pair[p] = (x/k,y/k)
            truth.append(pair)
    return truth+[a,a]


def extremes(table,rows):
    k = {int(p):n for p,n in table["sizes"].items()}
    need(len(k)==233 and (prod(k.values())-1).bit_length()==table["bits"],"Code")
    for p,n in k.items():
        cap = rows[p]
        need(F(2,n)+cap/2<=EPS<F(2,n-1)+cap/2,"Local cell slack")
        # The whole interval is covered by translated copies of one cell.
        for j in (0,n-1):
            for x in (F(4*j,n)-2,F(4*j+4,n)-2):
                for e in (cap,-cap):
                    a,b = receive(j,{p:n},{p:e})[p]
                    need(max(abs(a-x),abs(b-x))<=EPS,"Cell corner")
    return k


def stress(data,policy):
    truth = labels()
    need(data["ticks"]==T and len(truth)==data["states"]==9,"Products")
    out = []
    for run in data["stress"]:
        b = run["depth"]
        price = {int(p):F(a["multiplier"])*BASE/2**b for p,a in policy["rows"].items()}
        table = policy["table"].get(str(b))
        k = extremes(table,price) if table else None
        worst,pair,outer,coded = F(0),F(0),F(0),F(0)
        hits = dict(inner=0,outer=0,coded=0)
        for j,state in enumerate(truth):
            for p,v in run["inner"].items():
                d = max(abs(F(x,T)-y) for x,y in zip(v[j],state[int(p)],strict=True))
                pair = max(pair,d)
                hits["inner"] += d<=EPS
                worst = max(worst,d/(price[int(p)]+F(1,T)))
            differences = {int(p):F(v[j],T) for p,v in run["outer"].items()}
            for p,d in differences.items():
                x,y = state[p]
                err = abs(d-x+y)
                outer = max(outer,err)
                hits["outer"] += err<=EPS
                worst = max(worst,err/(price[p]+F(1,T)))
            if k:
                code = send(state,k)
                need(code.bit_length()<=table["bits"],"Message")
                for p,(x,y) in receive(code,k,differences).items():
                    err = max(abs(x-state[p][0]),abs(y-state[p][1]))
                    coded = max(coded,err)
                    hits["coded"] += err<=EPS
        out.append(dict(depth=b,mode=run["mode"],inner=str(pair),outer=str(outer),
                        coded=str(coded) if k else None,hits=hits,worst_ratio=str(worst),
                        sites=run["sites"],bits=table["bits"] if k else 0))
        print(b,run["mode"],hits,*(round(float(x),7) for x in (pair,outer,coded,worst)))
    return out


def archived(answers):
    # Previously fitted even-sector enclosures, no label-driven swapping.
    ref = {r["id"]:r["truth"] for r in load("settle257.json")["rows"]}
    need(len(ref)==76 and sorted(ref)==list(range(76)),"Population")
    results = {}
    for p,rows in answers["inner"].items():
        need(len(rows)==76,"Missing level")
        out = []
        for i,(x,y) in enumerate(rows):
            v = ref[i][p]
            def error(pair):
                return max(abs(t-u) for t,z in zip(pair,v,strict=True) for u in z)
            out.append([error((x,y)),error((y,x)),error(rows[(i+1)%76])])
        results[p] = dict(upper_ticks=out,tests=76,
                          passed=[sum(100*t<=3*T for t in col) for col in zip(*out,strict=True)],
                          worst=max(row[0] for row in out))
    print("archived",[(p,a["passed"],a["worst"]/T) for p,a in results.items()])
    return results


def run():
    sealed,policy = map(load,("sealed258.json","thin258.json"))
    check(sealed["inputs"])
    check(policy["inputs"])
    return dict(stress=stress(sealed,policy),archive=archived(sealed["archive"]))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SOURCES}
    save("grade258.json",encoded(dict(inputs=src,**run())),write)
