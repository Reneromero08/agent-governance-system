"""Forecast finite peak schedules and outer depth without a witness table.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh clock259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import json
from collections import Counter
import numpy as np
from flint import arb,ctx

from major259 import TOP,GATE,LOW,build,design,price,rem,UNIT,top
from frame257 import ball
from thin258 import COORD,BASE,MAX,EPS,split
from peel227 import need,save,lock,digest,encoded,mode

PH = 10**12
MAG = 10**13
CUT = F(1,25)
RANGE = tuple(range(12,27))
GAP = F(1,1200)


def taper(length):
    if length==0:
        return {0:F(1)}
    c = [i*(length-i) for i in range(1,length)]
    norm = sum(x*x for x in c)
    return {2*i:F(sum(x*y for x,y in zip(c,c[abs(i):])),norm)
            for i in range(2-length,length-1)}


def tick(r):
    if r==1:
        return 0
    return int((ball(r).log()*PH).floor().unique_fmpz())


def spectrum(v,rows,which):
    # Integer log coordinates and upward mass bins for near arcs.
    # numerator bucket = signed norm m. m=0 flags every non-pure term.
    logs = [tick(F(m,5)) for m in COORD]
    need(100*PH<1200*logs[0] and logs[-1]<7*PH
         and min(np.diff(logs))-1>GAP*PH,"Clock geometry")
    ratios = {r:tick(r) for h in rows.values() for r in h}
    need(max(ratios.values())<7*PH,"Shift ceiling")
    samples = []
    cached = {}
    for i,h in rows.items():
        shifts = np.asarray([ratios[r] for r in h],dtype=np.int64)
        tag = np.asarray([1 if r==1 else -1 if r==4 else 0 for r in h],dtype=np.int64)
        for m,y,k in zip(COORD,logs,which,strict=True):
            if k!=i:
                continue
            # ceil(v_m * H_r * MAG) by upper-scaled multiplication.
            a = top(v[m],10**6)
            if i not in cached:
                cached[i] = np.asarray([top(t,MAG//10**3) for t in h.values()],dtype=np.int64)
            amp = cached[i]
            need(int(amp.max())*int(a)<2**62,"Product")
            samples.append((shifts+y,(amp*a+999)//1000,tag*m))
    data = [np.concatenate(t) for t in zip(*samples,strict=True)]
    order = np.argsort(data[0])
    q = tuple(z[order] for z in data)
    need(len(order)<2*10**6 and int(q[1].max())<3*MAG and
         int(q[1].sum())<2000*MAG and min(q[1])>=0,"Total mass")
    return q


def bucket(p,ell,data,L):
    # S_j = sum of positive masses in bins measuring log-distance
    # to the nearest odd multiple of log(p/5).
    phase,weight,flag = data
    out = np.zeros(28,dtype=np.int64)
    radius = int(CUT*PH)+64
    shifts = ell*tick(F(2))
    for k in range(-7,8,2):
        center = k*L-shifts
        if center+radius<phase[0] or center-radius>phase[-1]:
            continue
        lo = np.searchsorted(phase,center-radius)
        hi = np.searchsorted(phase,center+radius,side="right")
        delta = np.maximum(0,np.abs(phase[lo:hi]-center)-64)
        z = weight[lo:hi]
        if k==1 and ell in (0,-2):
            key = p if ell==0 else -p
            remove = flag[lo:hi]==key
            need(remove.sum()==1 and delta[remove][0]==0,"Direct cell")
            z = np.where(remove,0,z)
        # Bin j guarantees distance >= log(p/5)*2^-j. Bin 27
        # is left unresolved for every power in RANGE.
        cutoffs = np.asarray([(L+(1<<j))>>j for j in range(26,-1,-1)])
        j = 27-np.searchsorted(cutoffs,delta,side="right")
        np.add.at(out,j,z)
    return list(map(int,out))


def dc(L,ell,N,odd):
    # Bound a fourth-power kernel at the constant column.
    r = ell*tick(F(2))
    d = min(abs(r-k*L) for k in range(-8,9) if k%2==odd)-64
    need(d>0,"Constant resonance")
    return min(1,F(L+1,N*d)**4)


def efficiencies(p,window,data,v,whole,tail):
    L = tick(F(p,5))
    need(5*PH<L<7*PH and tick(F(2))*10<7*PH,"Peak spacing")
    w = taper(window)
    need(not window or (window<=16 and 2*p>MAX),"Even alias domain")
    gain = 1+w.get(-2,F(0))/128
    packed = {ell:bucket(p,ell,data,L) for ell in w}
    bands = [sum(w[t]*row[j] for t,row in packed.items())/MAG for j in range(28)]
    result = []
    total = sum(v.values())*whole
    max_v = max(v.values())
    for s in RANGE:
        N = 1<<s
        V = F(L+1,N*PH)
        far = min(1,(V/CUT)**4)
        all_arcs = 1+2*(2*V/GAP)**4
        near = sum(x/F(1<<max(0,4*(s-j))) for j,x in enumerate(bands))
        rest = sum(w.values())*(total*far+max_v*tail*all_arcs)
        mean = sum(w[t]*dc(L,t,N,1) for t in w)
        noise = 1+mean+sum(w[t]*dc(L,t,N,0) for t in w if t!=0)
        leak = near+rest+1400*mean
        # Return an upward quantization independent of the depth.
        result.append(dict(side=N,window=window,gain=str(gain),
                           near=top(near),rest=top(rest),dc=top(1400*mean),
                           noise=top(noise),leak=top(leak)))
    return result


def cost(case,b):
    return (F(case["noise"],UNIT)*(1+rem(BASE/2**b))+F(case["leak"],UNIT))/F(case["gain"])


def choose(p,v,table,baseline):
    # Compare the old and the new proof at every depth. No lower
    # price or product-specific information enters this operation.
    for b in range(LOW,baseline+1):
        if b==baseline:
            return dict(depth=b,side=0,window=0)
        if price(p,b,v,F(127,128))>EPS:
            continue
        for case in sorted(table,key=lambda z:(z["side"],z["window"])):
            amp = cost(case,b)
            if amp>=v[p]:
                continue
            err = price(p,b,v,amp)
            if err<=EPS:
                return dict(depth=b,cap=top(err),**case)
    raise ValueError("No valid choice")


def run():
    ctx.prec,ctx.threads = 192,1
    raw,v = design()
    base = json.loads(lock("thin258.json"))["rows"]
    rows,which,whole,tail = build(v)
    data = spectrum(v,rows,which)
    out = {}
    for p in split():
        if 5*p<=MAX:
            continue
        b = base[str(p)]["required"]
        options = efficiencies(p,0,data,v,whole,tail)
        plain = choose(p,v,options,b)
        if 2*p>MAX and plain["depth"]>LOW and price(p,plain["depth"]-1,v,F(127,128))<=EPS:
            options += efficiencies(p,16,data,v,whole,tail)
        best = choose(p,v,options,b)
        N = best["side"]
        # The first log at zero is reused. The other 2*N-2
        # additional real samples have their own arbitrary errors.
        readings = raw["sites"]+max(0,2*N-2)
        out[p] = dict(**best,old=b,plain=plain["depth"],readings=readings,
                      precision=best["depth"]*readings)
    need(len(out)==233,"Omitted outer direction")
    print("counts",Counter(r["side"] for r in out.values()),
          "window",[(p,t["depth"]) for p,t in out.items() if t["window"]])
    return dict(rows=out,unit=UNIT,mass=top(whole),tail=top(tail))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("clock259.py","major259.py","thin258.py",
           "thin258.json","residual257.py","frame257.py","limits257.py","atlas256.py",
           "PLAN259.md")}
    save("clock259.json",encoded(dict(inputs=src,**run())),write)
