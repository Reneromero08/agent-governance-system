"""Grade relative orientation against characters and independent even-sector interval fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from hashlib import sha256
from flint import arb,acb,ctx

from even230 import Inversion
from grade230 import LEVELS,enclose
from peel227 import HERE,digest,lock,mode,need,encoded,save

REG = "f3a9dc7957029ecc1bee4a9756bfea1f69ec8e52"
UNIT = 10**12
SRC = ("panel233.json","blind233.json","instrument233.json","ANCHOR_PLAN233.md",
       "grade230.py","even230.py","peel227.py")
PRIMES = ((2,1),(3,2),(4,1),(5,2))


def local(power,freq):
    def x(a,b):
        z = acb(a,b)
        return 2*(power*z.arg()+freq*abs(z).log()).cos()
    triples = [x(1,1),x(2,1),x(2,-1)]
    return dict(triple=list(map(enclose,triples)),
                gaps=[enclose(x(a,b)-x(a,-b)) for a,b in PRIMES])


def even(seed):
    # Cosine inversion independent of the producer's sine fit. For
    # coprime p,nu, D_(nu*p) - D_nu D_p equals A times the half-gap.
    other = PRIMES[1:]
    cross = [tuple(sorted((2*a-b,a+2*b),reverse=True)) for a,b in other]
    targets = [(1,1),(2,1),(4,3),*other,*cross]
    solver = Inversion(seed,22,21,(571,642))
    solver.cols = [solver.modes.index(v) for v in targets]
    rows = solver.certify()
    obs = [v+arb(0,sum(cost)) for v,*cost in rows]
    d,m,v = obs[:3]
    need(1+v-m*m>0,"Cannot orient")
    A = (1+v-m*m).sqrt()
    gaps = [2*A]+[2*(z-m*y)/A for y,z in zip(obs[3:6],obs[6:],strict=True)]
    return dict(triple=list(map(enclose,[d,m+A,m-A])),gaps=list(map(enclose,gaps)),
                coefficients=list(zip(targets,map(enclose,obs),strict=True)))


def references(seed):
    fresh = []
    for j in range(48):
        h = sha256(bytes.fromhex(seed)+bytes([j])).hexdigest()
        fresh.append(local(580+4*j,arb(int(h[:4],16)%4096+1)/32))
    primary = []
    conjugate = []
    for seed in LEVELS:
        row = even(seed)
        primary.append(row)
        d,a,b = row["triple"]
        conjugate.append(dict(triple=[d,b,a],gaps=[[-y,-x] for x,y in row["gaps"]]))
        print("Cosine",seed,row["gaps"],flush=True)
    return dict(fresh=fresh,primary=primary,conjugate=conjugate)


def grade_sign(v,lo,hi):
    need(v in (-1,0,1) and lo<=hi,"Decision")
    if not v:
        return "silent"
    if lo<=0<=hi:
        return "open"
    return "correct" if (v>0)==(lo>0) else "wrong"


def counts(items):
    return {k:items.count(k) for k in ("correct","silent","open","wrong")}


def grade(readings,labels,data):
    alice = []
    for row,ref in zip(readings,labels,strict=True):
        need(len(row["alice"])==5,"Arms")
        for k,(a,b) in enumerate(ref["triple"]):
            vals = [x[k] for x in row["alice"]]
            far = max(max(b-x,x-a) for x in vals)
            near = max(max(x-b,a-x,0) for x in vals)
            price = data["alice"]["bounds"]
            E = price["history"][-1] if k else price["ram"]
            alice.append((far,near,E))
        left,right = row["bob"]
        target = left["raw"]
        need(right["raw"]==[[-v for v in r] for r in target],"Reversal")
        for z in (left,right):
            need(z["corrected"]==[target,target,None],"Standard or refusal")
        need(len(target)==len(data["bob"])==8,"Filter coverage")
    threshold = 3*UNIT//100
    ac = dict(total=len(alice),hit=sum(x<=threshold for x,y,e in alice),
              miss=sum(y>threshold for x,y,e in alice),peak=max(x for x,y,e in alice),
              over=sum(x*10**6>e+10**6 for x,y,e in alice))
    out = []
    for i,d in enumerate(data["bob"]):
        need(d["prime"]==list(PRIMES[i%4]) and d["height"]==(50 if i<4 else 1000),"Layout")
        price = d["bounds"]
        table = []
        for row,ref in zip(readings,labels,strict=True):
            a,b = ref["gaps"][i%4]
            v,c,r = row["bob"][1]["corrected"][0][i]
            wrong = row["bob"][1]["raw"][i]
            stale = [-x for x in row["bob"][0]["raw"][i]]
            need(stale==wrong and (r==0 or r==c),"Control")
            table.append((max(b-v,v-a),grade_sign(c,a,b),grade_sign(r,a,b),
                          grade_sign(wrong[1],a,b),grade_sign(stale[2],a,b)))
        err,x,y,z,w = zip(*table,strict=True)
        out.append(dict(peak=max(err),over=sum(v*10**6>price["radius"]+10**6 for v in err),
                        pressure_over=sum(v*10**6+price["pressure"]>price["radius"]+10**6 for v in err),
                        clean=counts(x),robust=counts(y),reverse=counts(z),stale=counts(w)))
    return dict(alice=ac,bob=out)


def run(write):
    ctx.prec,ctx.threads = 144,1
    src = {k:digest(lock(k)) for k in SRC}
    src["grade233.py"] = digest((HERE/"grade233.py").read_bytes())
    panel,pred,data = [json.loads(lock(k)) for k in SRC[:3]]
    need(panel["seed"]==REG and pred["inputs"]["panel233.json"]==src["panel233.json"],"Plan")
    need(UNIT==data["scale"]==pred["unit"] and data["unit"]==10**18,"Units")
    anchors = [local(4,arb(1)),local(-4,arb(1)),local(0,arb(0))]
    for row,ref in zip(pred["anchors"],anchors,strict=True):
        a,b = ref["gaps"][0]
        sg = int(a>0)-int(b<0)
        need(row["message"]==sg and [v["correction"] for v in row["trials"]]==
             ([1,-1] if sg else [0,0]),"Calibration")
    refs = references(REG)
    scores = {}
    for name,r in refs.items():
        out = grade(pred["groups"][name],r,data)
        scores[name] = out
        print(name,out["alice"],[(v["clean"]["correct"],v["robust"]["correct"],
              v["clean"]["wrong"],v["over"],v["pressure_over"]) for v in out["bob"]])
    save("grade233.json",encoded(dict(inputs=src,unit=UNIT,anchors=anchors,refs=refs,
                                     results=scores)),write)


if __name__=="__main__":
    run(mode())
