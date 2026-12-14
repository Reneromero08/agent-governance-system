"""Predict orientation with continuous shared witnesses before grading fresh trials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repeat236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from flint import arb,ctx
import json
import subprocess

from blind236 import packets,SETS
from common236 import scan
from bound235 import load
from panel234 import key
from panel235 import points
from panel233 import lattice
from panel236 import packet
from peel227 import HERE,digest,lock,mode,need,save

PLAN = "COMMON_PLAN236.md"
SRC = (PLAN,"repeat236.py","common236.py","panel236.py","blind236.py","read236.py",
       "panel236.json","bound236.json","panel235.json","bound235.json","panel235.py",
       "panel234.py","panel233.py","read235.py","bound235.py","peel227.py")
NEW = ("normal","faint")


def new_cases(seed,kind):
    for j in range(96):
        h = key(seed,kind+".frequency",j)
        a,b = [1+int.from_bytes(h[i:i+2],"big")%128 for i in (0,2)]
        if kind=="faint":
            b = 128
        f = 4*a*arb.pi()/arb(13).log()
        g = 4*b*arb.pi()/arb(5).log()
        power = (17000 if kind=="normal" else 17500)+4*j
        for y in (f,g,-f-g):
            yield power,y*32,0


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {p:digest(lock(p)) for p in SRC}
    name = "repeat236.json"
    seed = (subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                     "--",PLAN],cwd=HERE,text=True).strip() if write
            else json.loads(lock(name))["seed"])
    need(len(seed) in (40,64),"Seed")
    opts = load("bound236.json")["options"]
    readers = load("bound235.json")["readers"]
    sites = points()+[(s*4*d["m"],arb(d["t"])/1000) for d in opts for s in (-1,1)]
    data,old = load("panel236.json"),load("panel235.json")
    fresh,forecasts = {},{}
    for k in (*NEW,*SETS):
        if k in NEW:
            raw = lattice(list(new_cases(seed,k)),sites)
            values = [packet(seed,k+str(j),raw[3*j:3*j+3],k) for j in range(96)]
            fresh[k] = values
        else:
            values = list(packets(data,old,k))
        trial = {}
        for tag in ("clean","pressure"):
            batch = []
            for row in values:
                p,v = scan(row,readers,opts,tag=="pressure")
                r,u = scan(row,readers,opts,tag=="pressure",True)
                need(r==p and u==v[::-1],"Mirror")
                batch.append([p,v])
            trial[tag] = batch
        forecasts[k] = trial
        print(k,len(values),flush=True)
    obj = dict(inputs=src,seed=seed,fresh=fresh,forecasts=forecasts)
    raw = (json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
    save(name,raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())
