"""Separate purchase decisions on the first shuffled measurements from follow-up replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh screen241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from hashlib import sha256
from flint import ctx
from bound235 import load,pins
from companion241 import PLAN
from forecast241 import triples,pool
from forecast240 import ARMS
from gas240 import MENU
from pairs239 import raw
from inspect240 import validate,columns
from match240 import prepare,assess
from select240 import alphabet
from pilot238 import compact
from peel227 import need,mode,save,encoded,digest,lock

SRC = (PLAN,"first241.json","forecast241.json","companion241.json","screen241.py",
       "forecast241.py","match240.py","select240.py","inspect240.py","gas241.py","gas240.py",
       "low_wave239.json","high_wave239.json","gas240.json","extend240.json","pilot238.py",
       "read239.py","binding239.py","colour238.py","review238.py","common236.py","pairs239.py",
       "read235.py","read236.py","predict238.py","panel234.py","bound235.json","bound236.json",
       "witness236.py","certificate239.py","forecast240.py","peel227.py")


def rows(group,second=False):
    old = [u[:16]+[0]*4+v[:4 if second else 2] for u,v in
           zip(raw(),load("extend240.json")["extra"],strict=True)]
    old += [u[:16]+[0]*4+u[20:24 if second else 22] for u in load("gas240.json")["lifts"]]
    new = [u[:16]+[0]*4+u[16:] for u in load("first241.json")["lifts"]]
    if second:
        new = [u+v for u,v in zip(new,load("second241.json")["lifts"],strict=True)]
    need(len(old)==64 and len(new)==22 and MENU==(0,5,7,6) and
         all(len(v)==(24 if second else 22) for v in old+new),"Probe layout")
    return new if group=="new" else old+new


def decide(links):
    # The same definition as select240.evaluate. No source message or prediction.
    bins = {}
    for p,seq in links:
        for w in seq:
            bins.setdefault(alphabet(p,w[0]),set()).add(p)
    need(bins,"No links")
    return sorted((list(a),sorted(v)) for a,v in bins.items() if len(v)>1)


def scan(g,stress,seed):
    source = rows(g)
    menu = ARMS["single"]
    tests = validate(columns(source,menu,stress),pool(g))
    buys,actual,sign,detail = [],[],[],{}
    check = sha256()
    count = 0
    for i,t in enumerate(triples(g)):
        tag = g+str(i)
        b,z = prepare([source[k] for k in t],tag,seed,menu,stress)
        r = assess(seed,tag,b,z)
        choices = decide(r["links"])
        need(bool(choices)==("split" in r["failures"]),"Rank rule")
        if choices:
            buys.append(i)
            detail[i] = dict(triple=t,ties=choices,report=r)
        if not r["direction"]:
            sign.append(i)
        if "split" in r["misses"]:
            actual.append(i)
        check.update(compact(r))
        count += 1
    f = load("forecast241.json")["groups"][g]
    need(count==f["n"] and set(actual)<=set(buys),"Coverage")
    errors = {k:dict(extra=sorted(set(v)-set(buys)),missed=sorted(set(buys)-set(v)))
              for k,v in f["alarms"].items()}
    print(g,stress,count,"buys",buys,"actual",actual,"sign ties",len(sign),flush=True)
    print({k:[len(v["extra"]),len(v["missed"])] for k,v in errors.items()},flush=True)
    return dict(n=count,slack=tests,buys=buys,actual=actual,sign=sign,details=detail,
                errors=errors,digest=check.hexdigest())


def run(write):
    ctx.threads,ctx.prec = 1,192
    seed = digest(lock(PLAN))
    lock("first241.json")
    result = {}
    for stress in (False,True):
        for g in ("new","mixed"):
            result[g+("_stress" if stress else "")] = scan(g,stress,seed)
    save("screen241.json",encoded(dict(inputs=pins(*SRC),results=result)),write)


if __name__=="__main__":
    run(mode())
