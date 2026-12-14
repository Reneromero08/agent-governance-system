"""Obtain independent shuffled noisy reports of the same two prime projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh stream237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

import json
from flint import arb,ctx
from panel234 import key,perm,hide
from panel235 import points
from panel233 import lattice
from bound235 import load,pins
from read235 import SHIFT
from rank237 import ARMS,N,VISITS
from peel227 import HERE,digest,mode,save,need

REG = "register237.json"
GROUPS = ("balanced","faint","picard")


def characters(seed,k):
    for i in range(96):
        h = key(seed,k+".angles",i)
        a,b = [1+int.from_bytes(h[j:j+2],"big")%128 for j in (0,2)]
        if k=="faint":
            b = 128
        f = 4*a*arb.pi()/arb(13).log()
        g = 4*b*arb.pi()/arb(5).log()
        for z in (f,g,-f-g):
            yield (18000 if k=="balanced" else 18500)+4*i,z*32,0


def visits(seed,k,i,h,rows):
    # Apply independent signed errors to the existing two log readings.
    # Shuffle the displayed list again at every visit.
    ans = []
    for j in range(VISITS):
        tag = f"{k}.{i}.{h}.{j}"
        group = []
        for r in perm(seed,tag+".order",N):
            l,u = rows[r]
            m = int.from_bytes(key(seed,tag+".offset",r)[:8],"big")%(2*SHIFT+1)-SHIFT
            group.append(l-u+2*m)
        ans.append(group)
    return ans


def make(seed,k,opts):
    if k=="picard":
        for i,(a,x,y,bank) in enumerate(load("panel236.json")["picard"]):
            yield [a,x,y,[visits(seed,k,i,h,bank[h]) for h in ARMS]]
        return
    sites = points()+[(4*m*d["m"],arb(d["t"])/1000) for d in opts for m in (-1,1)]
    raw = lattice(list(characters(seed,k)),sites)
    for i in range(96):
        r = raw[3*i:3*i+3]
        tag = k+str(i)
        a,x,y = [hide(seed,tag+s,[v[u:w] for v in r]) for s,u,w in
                 ((".a",0,8),(".x",8,10),(".y",10,16))]
        yield [a,x,y,[visits(seed,k,i,h,[v[16+2*j:18+2*j] for v in r]) for j,h in enumerate(ARMS)]]


def run(write):
    ctx.prec,ctx.threads = 192,1
    reg = load(REG)
    need(pins(*reg["inputs"])==reg["inputs"],"Registration drift")
    seed = digest((HERE/REG).read_bytes())
    opts = [load("bound236.json")["options"][h] for h in ARMS]
    groups = {}
    for k in GROUPS:
        groups[k] = list(make(seed,k,opts))
        need(len(groups[k])==(220 if k=="picard" else 96),"Size")
        print(k,len(groups[k]),flush=True)
    raw = (json.dumps(dict(seed=seed,samples=groups),separators=(",",":"),sort_keys=True)+"\n").encode()
    save("stream237.json",raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())
