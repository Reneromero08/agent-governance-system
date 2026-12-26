"""After the seal, encode legal noisy packets. No training examples.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: the public menu, group assignments, sealed axes and earlier rivals.
VERIFICATION INPUTS: no reader decisions.
"""
from receipts import read,save,pin,need,S,E
from reader20 import SEAL
from random import Random
from fractions import Fraction as F


def recipes(part,side,tie):
    for i in part:
        yield "column",[(i,1)]
    yield "uniform",[(i,1) for i in part]
    yield "dense",[(i,1+(i*7919+13)%1031) for i in part]
    if tie:
        yield "rival",list(zip(part,tie["xy"[side]],strict=True))


def encode(table,recipe,axes,side):
    # Push both coordinates towards the other class. Per coordinate
    # displacement below 0.65 times the certified absolute floor.
    sign=2*side-1
    weight=sum(w for i,w in recipe)
    out=[]
    for plane,(u,v) in zip(table,axes):
        k=max(abs(u),abs(v))
        coeff=sum(w*(u*plane[i][0]+v*plane[i][1]) for i,w in recipe)
        delta=sign*(abs(u)+abs(v))*(S//E*13//20)
        out.append(round(F(coeff+weight*delta,weight*k)))
    return out


def run():
    need(pin("instruments.json")==SEAL,"instruments")
    table=read("menu")
    groups=read("groups")["groups"]
    challenges=[]
    for p,panel in enumerate(read("instruments")["panels"]):
        for j,t in enumerate(panel["tasks"]):
            if "program" not in t:
                continue
            for side in range(2):
                part=sorted(i for h,g in enumerate(groups[p]["parts"])
                            if int(h not in t["cut"])==side for i in g)
                for kind,recipe in recipes(part,side,t["costs"]["raw"]["tie"]):
                    reply=encode(table[p],recipe,t["program"]["axes"],side)
                    challenges.append(([p,j,reply],[side,kind,recipe]))
    Random(2009009).shuffle(challenges)
    public,truth=map(list,zip(*challenges))
    save("packets",public)
    save("answers",truth)
    print(len(public),"mixtures",sum(len(m) for _,_,m in public),"scalar records")


if __name__=="__main__":
    run()
