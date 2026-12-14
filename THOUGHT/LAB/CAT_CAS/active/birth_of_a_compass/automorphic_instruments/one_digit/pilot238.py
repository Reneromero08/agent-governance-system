"""Acquire two lists and seal third-probe forecasts before synthesizing the bank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pilot238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import json
from flint import ctx,arb
from bound235 import load,pins
from panel233 import lattice
from panel234 import key,hide
from panel235 import points
from ask238 import plan
from peel227 import digest,save,mode,need,lock

PLAN = "PLAN238.md"
INPUTS = (PLAN,"pilot238.py","predict238.py","expose238.py","ask238.py","freeze238.py",
          "panel233.py","panel234.py","panel235.py","panel236.json","bound235.json",
          "bound236.json","bound235.py","read235.py","read236.py","common236.py",
          "witness236.py","angular229.py","lattice229.py","blind234.py","peel227.py")
GROUPS = {"balanced":19000,"faint":19500,"transfer":20000}


def prefix(k):
    return (1,2) if k=="transfer" else (0,5)


def cases(seed,k):
    for i in range(96):
        h = key(seed,k+".frequency",i)
        a,b = [1+int.from_bytes(h[j:j+2],"big")%128 for j in (0,2)]
        if k=="faint":
            b = 128
        f,g = 4*a*arb.pi()/arb(13).log(),4*b*arb.pi()/arb(5).log()
        for t in (f,g,-f-g):
            yield GROUPS[k]+4*i,32*t,0


def sites(ds,idx):
    return [(s*4*ds[j]["m"],arb(ds[j]["t"])/1000) for j in idx for s in (-1,1)]


def coded(v,mirror):
    return [[row[j^int(mirror)] for j in range(len(row))] for row in v]


def flip(seed,k,i):
    return bool(key(seed,k+".frame",i)[0]&1)


def acquire(seed,k,ds):
    idx = prefix(k)
    if k=="picard":
        for a,x,y,b in load("panel236.json")["picard"]:
            yield [a,x,y,[b[t] for t in idx]]
        return
    raw = lattice(list(cases(seed,k)),points()+sites(ds,idx))
    for i in range(96):
        tag = k+str(i)+"."
        def take(name,l,h):
            v = hide(seed,tag+name,[r[l:h] for r in raw[i*3:i*3+3]])
            return coded(v,name!="a" and flip(seed,k,i))
        yield [take("a",0,8),take("x",8,10),take("y",10,16),
               [take("z"+str(j),16+2*n,18+2*n) for n,j in enumerate(idx)]]


def compact(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def run(write):
    ctx.threads,ctx.prec = 1,192
    reg = load("register238.json")
    fix = load("repair238.json")
    need(fix["inputs"]==pins(*fix["inputs"]),"Correction drift")
    need(dict(reg["inputs"],**fix["replacements"])==pins(*INPUTS),"Registration drift")
    need(set(fix["replacements"])=={"pilot238.py","predict238.py","freeze238.py"},"Rule drift")
    seed = digest(lock("register238.json"))
    readers,opts = load("bound235.json")["readers"],load("bound236.json")["options"]
    first,calls = {},{}
    for k in (*GROUPS,"picard"):
        task = "link" if k=="picard" else "sign"
        rows = list(acquire(seed,k,opts))
        need(len(rows)==(220 if k=="picard" else 96),"Size")
        first[k] = rows
        calls[k] = {}
        for name in (("nominal",) if k=="picard" else ("nominal","stress")):
            calls[k][name] = [plan(row,readers,opts,prefix(k),name=="stress",False,task) for row in rows]
        print(k,len(rows),flush=True)
    body = compact(dict(inputs=pins("register238.json","repair238.json",*INPUTS),
                        seed=seed,rows=first,calls=calls))
    save("pilot238.json",body,write)
    print(digest(body))


if __name__=="__main__":
    run(mode())
