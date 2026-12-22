"""One observer per process. Share only lists of compatible scales and shifts.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
from pathlib import Path
from functools import lru_cache
import json,sys
from flint import arb,acb,ctx

M=10**6


def need(x,msg):
    if not x:
        raise ValueError(msg)


def read(name):
    return json.loads(Path(name+".json").read_text())


def save(name,obj,check):
    if check:
        need(obj==read(name),"drift "+name)
    else:
        with Path(name+".json").open("x") as f:
            f.write(json.dumps(obj,separators=(",",":"))+"\n")


def guard(names,output):
    allowed={x+".json" for x in names}
    def hook(event,args):
        if event=="open" and args[0]==output+".json" and args[1]=="x":
            return
        if event=="open" and args[0] not in allowed:
            raise PermissionError(str(args[0]))
    sys.addaudithook(hook)
    try:
        read("key")
    except PermissionError:
        return
    raise ValueError("access gate")


def signal(pair):
    a,b=pair
    t=arb(0,arb("1e-18").upper())
    return acb(arb(a)/10**24+t,arb(b)/10**24+t)


def height(p,k):
    if k<3:
        return arb(4)/10+k*2*arb.pi()/arb(p).log()
    return arb([85,140,191][k-3])/100


@lru_cache(None)
def gamma(p,r,k):
    t=height(p,k)
    return acb(r+arb(1)/2,t).gamma()*acb(0,-t*(2*arb.pi()).log()).exp()


def phasor(y):
    need(abs(y)>0,"unresolved zero")
    return y/y.conjugate()


def aliases(w,p):
    # Take the argument on a well separated chart. Include every possible wrap.
    if w.real>0:
        angle=w.arg()
    elif w.real<0:
        angle=(-w).arg()+arb.pi()
    else:
        need(not w.imag.contains(0),"argument chart")
        angle=w.arg()
    frac=angle/(2*arb.pi())
    need(arb(-1)<frac<1 and p**14>M,"wrap proof")
    result=[]
    for j in range(-1,16):
        v=((frac+j)*arb(p).log()).exp()
        l=max(1,int(v.lower().ceil().unique_fmpz()))
        h=min(M,int(v.upper().floor().unique_fmpz()))
        result.extend(range(l,h+1))
    return sorted(set(result))


def observe(p,raw):
    x=list(map(signal,raw))
    first=[]
    second=[]
    for r in range(13):
        a,b,c=[phasor(z*gamma(p,r,k)) for k,z in enumerate(x)]
        first.extend([r,d] for d in aliases(a/b,p))
        second.extend([r,d] for d in aliases(b/c,p))
    both=[t for t in first if t in second]
    return dict(first=first,repeat=second,both=both)


def intersect(a,b):
    return sorted(set(map(tuple,a)) & set(map(tuple,b)))


def join(a,b):
    # No raw sample, phase or fitted coefficient enters this stage.
    return {key:[list(v) for v in intersect(a[key],b[key])]
            for key in ("first","repeat","both")}


if __name__=="__main__":
    ctx.prec=192
    mode=sys.argv[1]
    check=sys.argv[2:]==["--check"]
    need(check or not sys.argv[2:],"arguments")
    if mode in ("3","5"):
        name="laws"+mode
        guard(["clock"+mode]+([name] if check else []),name)
        records=[observe(int(mode),z) for z in read("clock"+mode)]
    else:
        need(mode=="join","mode")
        name="common"
        guard(["laws3","laws5"]+([name] if check else []),name)
        records=[join(a,b) for a,b in zip(read("laws3"),read("laws5"),strict=True)]
    save(name,records,check)
    for key in ["first","repeat","both"]:
        sizes=[len(rec[key]) for rec in records]
        print(name,key,len(sizes),min(sizes),max(sizes),sizes.count(1))
