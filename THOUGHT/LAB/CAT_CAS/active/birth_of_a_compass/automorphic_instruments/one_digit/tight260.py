"""Propagate the output weights back through sixteen transpose steps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tight260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from math import ceil
from flint import arb,ctx,fmpz_mat
import numpy as np
from grade254 import load
from frame257 import ball
from thin258 import (COORD,H,PH,UNIT,MASS,CUT,floor_phase,kernels,series,gain)
from major259 import design
from joint259 import charge
from posterior260 import U,PRICE,E,N
from contour260 import series as waves,contour,high
from peel227 import need,lock,digest,encoded,save,mode

SRC = ("TIGHTPLAN260.md","tight260.py","contour260.py","contour260.json",
       "thin258.py","thin258.json","major259.py","joint259.py",
       "posterior260.py","posterior260.json","frame257.py")
D = 10**8
S = 10**6
STEPS = 16


def influence(d,phase):
    near,mu,tail,_ = series()
    widths = d["L"]
    tab,g,_,_ = kernels(widths,N,phase,near)
    den = UNIT*MASS//D
    mat = (tab+den-1)//den
    need(digest(mat.astype("<i8").tobytes())==d["matrix"] and g==F(d["g"]),
         "Original frame")
    means = gain(N,widths,phase)[1]
    # The unit atom and largest 20 reciprocal shifts now pay for
    # individual far cells, even if an exact cancellation is available.
    atoms = [(F(1),F(1))]+sorted(near.items(),key=lambda t:(-t[1],t[0]))[:20]
    w = np.array(list(map(floor_phase,phase)),dtype=np.int64)
    period = floor_phase(2*arb.pi())
    extra = np.zeros_like(mat)
    need(PH==MASS==100*D and CUT*PH==500000000 and
         sum(ceil(v*MASS) for _,v in atoms)<2*MASS,"Far cell scale")
    for r,weight in atoms:
        h = floor_phase(ball(r).log()*ball(H)/2) if r>1 else 0
        for sign in (1,-1):
            dist = (w[None,:]+h-sign*w[:,None])%period
            dist = np.minimum(dist,period-dist)
            take = dist>=int(CUT*PH)-16
            k = np.maximum(499,(dist-16)//10**6)
            # Retained distances are >= k/10^4. Use cot(x)<=1/x.
            cap = 100+(4*10**10+k*k-1)//(k*k)
            need(int(cap.max())<=161000 and 4*MASS*161000<2**60,"Accumulator")
            extra += take*cap*ceil(weight*MASS)
    slack = []
    rest = 1+mu-sum(v for _,v in atoms)
    need(rest>0,"Omitted shifts")
    for i,(a,c) in enumerate(zip(widths,means,strict=True)):
        size = a*(2*N-a)
        div = size*100*MASS//D
        mat[i] += (extra[i]+div-1)//div
        total = 1+27/(size*g*g)
        far = 2*(1+4/CUT**2+4/(CUT*g))/size
        slack.append(ceil(D*2*(total*(tail+c*(1+mu))+far*rest)))
    return mat,slack,means,[str(r) for r,_ in atoms]


def product(n,a,b,x=None):
    # Compact formula from the second difference. Include endpoints
    # at +/-n in the difference even though the product vanishes there.
    a,b = sorted((a,b))
    den = a*(2*n-a)*b*(2*n-b)
    if x is None:
        return (a*a*(2*n-2*a+1)+(a-1)*a*(2*a-1)//3)/arb(den)
    s = (x/2).sin()
    block = ((a-1)*x/2).sin()*((2*n-a)*x/2).cos()/s
    return (a*((n-b)*x).cos()+(a-1)*((n-a)*x).cos()
            -2*block-(n*x).cos())/(2*den*s*s)


def joint(d,phase,w,means):
    lens = [min(a,2*N-a) for a in d["L"]]
    t = arb(0)
    for i,(a,x) in enumerate(zip(lens,phase,strict=True)):
        for j in range(i+1):
            b,y = lens[j],phase[j]
            diff = product(N,a,b,x-y if i!=j else None)
            entry = abs((diff+product(N,a,b,x+y))/2)
            t += w[i]*w[j]*(1 if i==j else 2)*entry
    noise = 2*((2*N-1)*t).sqrt()
    dc = 2*sum(h*c for h,c in zip(w,means,strict=True))
    return noise+ball(dc)


def rates(d,v):
    phases = [(arb(m)/5).log()*ball(H)/2 for m in COORD]
    m,slack,dc,atoms = influence(d,phases)
    mat = fmpz_mat(m.tolist())
    u = [high(x*S) for x in charge(F(1,2))]
    w = [0]*len(u)
    for _ in range(STEPS):
        w = [a+b for a,b in zip(w,u,strict=True)]
        u = [(int(x)+D-1)//D for x in (fmpz_mat([u])*mat).tolist()[0]]
    def cost(a):
        return sum(x*v[q] for x,q in zip(a,COORD,strict=True))/S
    remainder = cost(u)+F(sum(a*b for a,b in zip(w,slack,strict=True)),D*S)*max(v.values())
    shared = high(PRICE*ball(E)*joint(d,phases,w,dc)/S)
    return dict(atoms=atoms,projection=shared,dynamics=str(remainder),
                residual=str(cost(w)),steps=STEPS,matrix=digest(m.astype("<i8").tobytes()))


def radius(d,rate,record):
    t = F(record["projected"],U)
    beta = E+t/(1-F(d["rate"]))
    dynamics = ceil(PRICE*beta*F(rate["dynamics"]))
    residual = ceil(PRICE*t*F(rate["residual"]))
    return dict(radius=rate["projection"]+dynamics+residual,
                dynamics=dynamics,residual=residual)


def run():
    ctx.prec,ctx.threads = 192,1
    d,v = design()
    rate = rates(d,v)
    records = load("posterior260.json")["rows"]
    original = load("contour260.json")["rows"]
    out = []
    for row,p,first in zip(records,waves(records),original,strict=True):
        need(row["input"]==first["input"],"Changed input")
        path = radius(d,rate,row)
        box = contour(p,path["radius"])
        out.append(dict(**path,input=row["input"],rectangle=box))
    r = [p["radius"] for p in out]
    print("Radii",min(r)/PRICE,max(r)/PRICE,"projection",rate["projection"]/PRICE)
    print("Issued",sum(p["rectangle"]["count"] is not None for p in out))
    return dict(unit=PRICE,rate=rate,rows=out)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("tight260.json",encoded(dict(inputs=src,**run())),write)
