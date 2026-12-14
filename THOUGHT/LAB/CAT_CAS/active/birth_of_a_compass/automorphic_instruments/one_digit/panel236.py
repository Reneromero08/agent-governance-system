"""Shuffle mixed projections independently and preserve the earlier association fault.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from itertools import combinations
import json
import subprocess
from flint import ctx,arb
from panel233 import lattice
from panel234 import hide,key
from panel235 import points,draws,fresh
from bound235 import load
from panel231 import wave
from peel227 import HERE,lock,need,save,digest,encoded,mode

PLAN = "LINK_PLAN236.md"
SRC = (PLAN,"bound236.py","bound236.json","panel236.py","read236.py","blind236.py",
       "bound235.py","bound235.json","read235.py","panel235.py","panel235.json",
       "panel234.py","panel233.py","panel231.py","picard230.py","produce230.py",
       "angular229.py","lattice229.py","peel227.py")


def balanced(seed):
    for j in range(96):
        w = key(seed,"balance",j)
        a,b = [int.from_bytes(w[i:i+2],"big")%128+1 for i in (0,2)]
        f,g = a*4*arb.pi()/arb(13).log(),b*4*arb.pi()/arb(5).log()
        for y in (f,g,-f-g):
            yield (15000+j*4,y*32,0)


def packet(seed,tag,raw,kind):
    # Each column is a separate shuffled list. Only Alice retains her own links.
    n = (len(raw[0])-16)//2
    obs = [hide(seed,tag+".z"+str(k),[r[16+2*k:18+2*k] for r in raw])
           for k in range(n)]
    if kind=="replay":
        return obs
    a = hide(seed,tag+".a",[r[:8] for r in raw])
    x = hide(seed,tag+".x",[r[8:10] for r in raw])
    y = hide(seed,tag+".y",[r[10:16] for r in raw])
    return [a,x,y,obs]


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    name = "panel236.json"
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--",PLAN],cwd=HERE,text=True).strip()
    else:
        seed = json.loads(lock(name))["seed"]
    need(len(seed) in (40,64),"Missing registration")
    mix = [(s*4*p["m"],arb(p["t"])/1000) for p in load("bound236.json")["options"]
           for s in (-1,1)]
    sites = points()+mix
    need(len(sites)==32 and len({abs(m) for m,t in sites})==16,"Site count")
    obj = dict(inputs=src,seed=seed)
    old = load("panel235.json")
    for kind,cases in (("replay",list(draws(old["seed"]))),("balanced",list(balanced(seed))),
                       ("ordinary",fresh(seed,"regular",15500,48*3))):
        rows = lattice(cases,mix if kind=="replay" else sites)
        if kind=="replay":
            # No new measurement of either base coordinate. Score the exact old fault.
            rows = [[0]*16+r for r in rows]
        obj[kind] = [packet(seed,kind+str(j),rows[3*j:3*j+3],kind)
                     for j in range(len(rows)//3)]
        print(kind,len(obj[kind]),flush=True)
    lifts = [r for pair in wave(sites) for r in pair]
    obj["picard"] = [packet(seed,"picard"+str(j),[lifts[i] for i in ids],"picard")
                     for j,ids in enumerate(combinations(range(12),3))]
    raw = (json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
    save(name,raw,write)
    print("Picard",len(obj["picard"]),digest(raw))


if __name__=="__main__":
    run(mode())
