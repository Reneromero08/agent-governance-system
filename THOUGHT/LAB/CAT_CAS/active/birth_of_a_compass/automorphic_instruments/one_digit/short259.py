"""Redistribute one existing packet across odd cosine powers and price every correction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh short259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import comb
from collections import Counter
import json
import numpy as np
from flint import arb,ctx

from major259 import build,design,price,rem,UNIT,top
from frame257 import ball
from clock259 import spectrum,tick,MAX,EPS,BASE,COORD
from peel227 import save,digest,need,encoded,lock,mode

S = 10**10
U = 10**6
D = 10**5
LIMIT = 11
ODDS = list(range(1,LIMIT+1,2))
ARC = F(3,25)
GAP = F(1,2700)


def harmonics(k):
    return {h:F(comb(k,(k-h)//2),comb(k,k//2)) for h in ODDS if h<=k}


def floor_s(x):
    return int((S*x).floor().unique_fmpz())


def cap(x):
    return int((x*U).upper().ceil().unique_fmpz())


def make_table(v,rows,group):
    phase,weight,tag = spectrum(v,rows,group)
    # Log ticks are 1e-12. Weights are upper masses in 1e-13.
    phase = phase*87//20000
    weight = (weight+9999)//10000
    period = floor_s(arb.pi()*2)
    need(phase[0]>int(ARC*S) and phase[-1]+int(ARC*S)<period and
         weight.sum()<2000*10**9,"Support")
    orig = [floor_s((arb(q)/5).log()*87/200) for q in COORD]
    need(min(np.diff(orig))-1>S*GAP,"Spacing")
    sine = np.array([cap((arb(i+1)/(2*D)).sin()) for i in range(314159)]+[U])
    return phase,weight,tag,period,sine


def fold(p,ell,N,table,whole,tail,v):
    # Exact upper bins for the two sinc numerators including the
    # rounding of angular coordinates, period, product and wrap.
    phase,weight,tag,period,sine = table
    j = 2*N-ell
    norm = ell*j
    omega = (arb(p)/5).log()*87/200
    a = floor_s(omega)
    cut = int(ARC*S)+40
    total = 1+27/(norm*GAP*GAP)
    far = 2*(1+4/(ARC*ARC)+4/(ARC*GAP))/norm
    burden = 2*max(v.values())*(total*tail+far*whole)
    need(1002*U**2<2**60 and 2*U*S<2**60 and
         F(501,500)*(1-F(121,1000)**2/24)**2>=1,"Sinc loss")
    def sinc(k,d):
        rem = k*d%period
        u = np.minimum(rem,period-rem)+60*k
        top = sine[np.minimum(314159,u//(S//D))]
        bot = k*np.maximum(1,d-40)
        return np.minimum(U,(top*(2*S)+bot-1)//bot)
    leak = {}
    dc = {}
    for h in ODDS:
        acc = 0
        for sign in (1,-1):
            center = (sign*h*a)%period
            lo,hi = np.searchsorted(phase,(center-cut,center+cut+1))
            d = np.abs(phase[lo:hi]-center)
            prod = sinc(ell,d)*sinc(j,d)
            val = np.minimum(U,(501*prod+500*U-1)//(500*U))
            val[d<=40] = U
            if h==sign==1:
                remove = tag[lo:hi]==p
                need(remove.sum()==1 and d[remove][0]<=40,"Matched column")
                val[remove] = 0
            acc += int(weight[lo:hi]@val)
        u = h*omega/2
        dc[h] = F(int((abs((ell*u).sin()*(j*u).sin()/(norm*u.sin()**2))
                       *UNIT).upper().ceil().unique_fmpz()),UNIT)
        leak[h] = F(acc,U*10**9)+burden+2*dc[h]*max(v.values())*whole*total
    # Compute the absolute moment directly, using the cosine power
    # polynomial before centering. Charge centering separately.
    values = [arb(min(ell,j)) for _ in ODDS]
    for i in range(1,N):
        c = abs((omega*i).cos())
        y = c*(2*min(N-i,ell,j))
        c2 = c*c
        for slot in range(len(ODDS)):
            values[slot] += y
            y *= c2
    budget = {}
    for k,mom in zip(ODDS,values,strict=True):
        labels = harmonics(k)
        raw = F(cap(2*mom*ball(sum(labels.values()))/norm),U)
        noise = raw+2*sum(dc[t]*x for t,x in labels.items())
        residual = sum(leak[t]*x for t,x in labels.items())
        budget[k] = dict(noise=top(noise),leak=top(residual))
    return budget


def run():
    ctx.prec,ctx.threads = 192,1
    d,v = design()
    rows,group,whole,tail = build(v)
    table = make_table(v,rows,group)
    forecasts = json.loads(lock("clock259.json"))["rows"]
    out = {}
    for key,forecast in forecasts.items():
        p = int(key)
        if not forecast["side"]:
            continue
        b = forecast["depth"]
        results = fold(p,d["L"][COORD.index(p)],d["sites"],table,whole,tail,v)
        for k,r in results.items():
            amp = F(r["noise"],UNIT)*(1+rem(BASE/2**b))+F(r["leak"],UNIT)
            r["cap"] = top(price(p,b,v,amp))
        winner = min(results,key=lambda k:results[k]["cap"])
        use = winner if results[winner]["cap"]<=EPS*UNIT else None
        out[p] = dict(depth=b,options=results,best=winner,use=use)
    print(Counter(r["use"] for r in out.values()))
    for p in (4001,4481,2837):
        print(p,[round(r["cap"]/UNIT,7) for r in out[p]["options"].values()])
    return dict(rows=out,sites=d["sites"],unit=UNIT)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("short259.py","clock259.py","major259.py",
        "clock259.json","thin258.json","thin258.py","PLAN259.md")}
    save("short259.json",encoded(dict(inputs=src,**run())),write)
