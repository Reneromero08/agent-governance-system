"""Stress the fixed short observer and the minimum-depth routes on numerical products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sample259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from random import Random
import numpy as np

from bridge256 import generate,coefficients
from grade254 import load
from observer258 import DIR,plan,SCALE,NS
from observer259 import base,short_row,compact,extra_bank,render,peak
from thin258 import H,BASE
from peel227 import mode,save,encoded,digest,lock,need

SOURCE = ("PLAN259.md","sample259.py","observer259.py","clock259.json","short259.json",
          "thin258.json","observer258.py","bridge256.py","atlas256.py")
UNIT = 10**12
DEEP = (4001,4481)


def mixed():
    # All outer differences just above tolerance with independent signs.
    rng = Random(259003)
    w = dict.fromkeys(generate(259003,F(0)),F(0))
    w[2,1],w[2,-1] = F(2),F(-2)
    for p,(x,y) in DIR.items():
        if 5*p>4624:
            w[x,y] = rng.choice((-1,1))*F(30001,2000000)
            w[x,-y] = -w[x,y]
    return w


def panel():
    w = generate(259001,F(0))
    items = [w,{(x,y if x==y else -y):v for (x,y),v in w.items()}]
    items.append(generate(259002,F(0))|{(2,1):F(1,10),(2,-1):F(-1,10)})
    for i in (-1,1):
        a = F(25010+i,20000)
        items.append(w|{(2,1):a,(2,-1):-a,(1,1):F(2*i)})
    for i in (-1,1):
        row = w|{(2,1):F(2),(2,-1):F(-2),(1,1):F(2*i)}
        for p in DEEP:
            x,y = DIR[p]
            row[x,y],row[x,-y] = i*F(30001,2000000),-i*F(30001,2000000)
        items.append(row)
    return items


def expansion(items):
    D = np.longdouble
    def convert(x):
        return D(str(x.numerator))/D(str(x.denominator))
    data = [coefficients(w) for w in items]
    ratio = np.array(NS,dtype=D)/5
    return np.array([[convert(z[q]/z[5]) for z in data] for q in NS])/ratio[:,None]**D(3.5)


def direct(t,coef):
    angle = t[:,None]*np.log(np.array(NS,dtype=np.longdouble)/5)/2
    u,v = np.cos(angle)@coef,np.sin(angle)@coef
    return np.log1p(2*u+u*u+v*v)/2


def ticks(x):
    return np.rint(x*SCALE).astype(np.int64)


def mark(x):
    return np.rint(x*UNIT).astype(np.int64).tolist()


def dust(b):
    return int(BASE*SCALE/2**b)-1


def short(bank,design,options):
    n = len(bank[0])
    step = np.longdouble(H.numerator)/H.denominator
    data = expansion(panel())
    clean = np.empty((n,data.shape[1]),dtype=np.int64)
    for j in range(0,n,256):
        clean[j:j+256] = ticks(direct(np.arange(j,min(j+256,n))*step,data))
    need(np.array_equal(clean[:,0],clean[:,1]),"Expected conjugate equality")
    result = []
    for tag in (0,4001,-4001,4481,-4481):
        packet = clean.copy()
        if tag:
            p = abs(tag)
            row = short_row(p,options[str(p)]["use"],bank,design["L"])
            packet += np.sign(tag)*(SCALE+np.where(row>=0,1,-1)*dust(27))[:,None]
        fit = base(bank,packet)
        result.append(dict(attack=tag,input=digest(packet.tobytes()),anchor=mark(fit[1]),
            old={p:mark(fit[2][p]) for p in DEEP},
            new={p:mark(compact(p,options[str(p)]["use"],fit,bank,design["L"])) for p in DEEP}))
    return result


def challenge(clean,b,j0):
    # Alternate on both clocks. j=0 belongs only to the base clock.
    j = np.arange(len(clean))+j0
    return clean+(SCALE+np.where(j%2,-1,1)*dust(b))[:,None]*np.array([0,1,-1])


def longer(p,bid,fit,coef,first):
    n = bid["side"]
    extra = extra_bank(p,n)
    logs = render(extra,coef.astype(float))
    j = np.array([0,1,1023,1024,2*n-2])
    D = np.longdouble
    t = 2*np.arccos(D(-1))*j/np.log(D(p)/5)
    err = np.max(np.abs(direct(t,coef)-logs[j]))
    need(err<2e-15 and abs(int(ticks(logs[:1])[0,0])-first)<2000,"Phase banks")
    paid = challenge(ticks(logs[1:]),bid["depth"],1)
    value,control = peak(p,bid,extra,fit,paid)
    return dict(new=mark(value),plain=mark(control) if control is not None else None,
                extra=digest(paid.tobytes()),check=int(np.ceil(err*SCALE)))


def all_prices(bank,design,prices,options):
    coef = expansion([mixed()])
    A,B = bank[:2]
    u,v = A@coef.astype(float),B@coef.astype(float)
    clean = ticks(np.log1p(2*u+u*u+v*v)/2)
    out = {}
    for b in sorted(set(r["depth"] for r in prices.values())):
        packet = challenge(clean,b,0)
        fit = base(bank,packet)
        for key,bid in prices.items():
            if bid["depth"]!=b:
                continue
            p = int(key)
            k = options.get(key,{}).get("use")
            record = dict(old=mark(fit[2][p]),input=digest(packet.tobytes()),depth=b,
                          sites=len(packet),one_less="abstain")
            if not bid["side"]:
                record.update(route="base",new=record["old"])
            elif k:
                record.update(route="reuse",new=mark(compact(p,k,fit,bank,design["L"])))
            else:
                record.update(route="peak",sites=bid["readings"],
                              **longer(p,bid,fit,coef,int(clean[0,0])))
            out[p] = record
        print(b,len(out),flush=True)
    return out


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    config = load("thin258.json")["design"]
    bank = plan(config)
    prices,options = (load(f+"259.json")["rows"] for f in ("clock","short"))
    tests = short(bank,config,options)
    rows = all_prices(bank,config,prices,options)
    save("sealed259.json",encoded(dict(inputs=src,ticks=UNIT,short=tests,rows=rows)),write)
