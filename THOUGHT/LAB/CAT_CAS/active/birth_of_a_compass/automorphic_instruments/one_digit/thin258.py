"""Enclose the componentwise dynamics of a folded trapezoidal sampler.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh thin258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil, prod
from flint import arb, ctx
import numpy as np

from atlas256 import angle, split, norms, MAX, EPS
from frame257 import ball
from residual257 import envelope
from limits257 import BASE, price, scale
from peel227 import lock, digest, save, encoded, mode, need

H = F(87,100)
ODD = [q for q in norms()[1:] if q%2]
COORD = sorted(ODD+[5<<k for k in range(1,9)])
W = len(COORD)
STEP, PH, UNIT, MASS = 10**5, 10**10, 10**7, 10**10
CUT, LIMIT = F(1,20), 900
MICRO = 10**6
OPTIONS = (10240,11264,12288)


def caps():
    env = envelope()
    a = {F(q,5):env[F(q,5)] for q in ODD}
    b = {F(1<<k):env[F(1<<k)] for k in range(1,9)}
    b[512] = b[16]*(b[32]+b[8]/128)
    need(W==620 and len(ODD)==612 and len(norms())==1268,"Support")
    need(set(norms())=={5,*ODD,*(5*s for s in b),
                       *(q*s for q in ODD for s in b if q*s<=MAX)},"Lost frequency")
    return a,b


def multiply(a,b):
    v = {}
    right = sorted(b.items())
    for r,x in a.items():
        for s,y in right:
            u = r*s
            if u>LIMIT:
                break
            v[u] = v.get(u,F(0))+x*y
    return v


def reciprocal(a):
    need(min(a)>=2,"Power series truncation")
    w = {F(1):F(1)}
    for _ in range(LIMIT.bit_length()-1):
        w = {F(1):F(1),**multiply(w,a)}
    return w


def series():
    # Positive series in ratios, before taking phases or folding.
    a,b = caps()
    p,q = sum(a.values()),sum(b.values())
    omitted = sum(x*y for r,x in a.items() for s,y in b.items() if 5*r*s>MAX)
    ab = multiply(a,b)
    num = {**a,**b,**ab}
    need(len(num)==len(a)+len(b)+len(ab) and LIMIT*5<MAX,"Disjoint factors")
    num[32] += b[8]/128
    num[64] += b[16]/128
    dome = p+q+p*q-omitted
    den = (1-p)*(1-q)-omitted
    need(0<dome<F(1,2) and den>0,"Zero or divergent majorant")
    # Excess at 512 in the rectangular parameter box is charged here too.
    entire = (dome+(b[8]+b[16])/128)/den
    near = multiply(num,multiply(reciprocal(a),reciprocal(b)))
    tail = entire-sum(near.values())
    need(0<tail<entire<1 and near[2]==b[2],"Majorant accounting")
    return near,entire,tail,dome


def windows(n):
    # Rational approximation to pi is used ONLY to design integer lengths.
    def row(q):
        z = F(355*q,113)/H
        k = max(1,round(n/z))
        return min(2*n-900,max(4*n//5,round(z*k)))
    return [row(q) for q in COORD]


def floor_phase(x):
    return int((x*PH).floor().unique_fmpz())


def uceil(x):
    return int((x*UNIT).upper().ceil().unique_fmpz())


def gain(n,width,w):
    # Bound sum |2*w_j*(cos(j*f)-K(f))| directly on the shared grid.
    half = floor_phase(arb.pi())
    cs = np.array([uceil((arb(i)/STEP).cos()) for i in range(157080)],dtype=np.int64)
    js = np.arange(n,dtype=np.int64)
    out,dc = [],[]
    for ell,u in zip(width,w,strict=True):
        j = 2*n-ell
        phase = js*floor_phase(u)%half
        # The true distance to pi Z differs by at most 3*i ticks.
        ang = np.maximum(0,np.minimum(phase,half-phase)-3*js)
        top = cs[ang//(PH//STEP)]
        weights = np.minimum(n-js,min(ell,j))*2
        weights[0] //= 2
        need(weights.sum()==ell*j and 2*n*n*UNIT<2**60,"Weight sum")
        v = (ell*u/2).sin()*(j*u/2).sin()/(ell*j*(u/2).sin()**2)
        dc.append(F(uceil(abs(v)),UNIT))
        out.append(2*F(int(weights@top),UNIT*ell*j)+2*dc[-1])
    return out,dc


def kernels(width,n,phase,near):
    # Each integer kernel cap is in UNIT ticks. Distances use PH ticks.
    # Every search interval lies inside (0,2*pi), including the cut guard.
    period = floor_phase(2*arb.pi())
    w = np.array(list(map(floor_phase,phase)),dtype=np.int64)
    gap = F(int(min(np.diff(w)))-1,PH)
    rad = int(PH*CUT)+8
    need(F(1,3000)<gap<F(1,2000) and 2*rad<w[0] and
         w[-1]+rad<period//2 and n in OPTIONS,"Arc separation")
    # upper sine for each bin of argument in doubled radians
    sn = np.array([uceil((arb(i+1)/(2*STEP)).sin()) for i in range(314159)]+[UNIT],dtype=np.int64)
    ell = np.array(width,dtype=np.int64)
    offset = np.asarray(COORD)
    tab = np.zeros((W,W),dtype=np.int64)
    used = dropped = 0
    def sinc_cap(k,d):
        a = (k*d)%period
        u = np.minimum(a,period-a)+20*k
        idx = np.minimum(314159,u//(PH//STEP))
        bot = k*np.maximum(1,d-8)
        return np.minimum(UNIT,(sn[idx]*(2*PH)+bot-1)//bot)
    terms = [(F(1),F(1))]+sorted(near.items())
    # Across all shifts and both signs even a single cell is < 4 UNIT MASS.
    need(4*UNIT*MASS<2**60 and sum(ceil(t*MASS) for r,t in terms)<2*MASS,
         "Kernel accumulator")
    for first in range(0,len(terms),32):
        group = terms[first:first+32]
        phases = [floor_phase(ball(r).log()*ball(H)/2) if r>1 else 0 for r,t in group]
        need(max(phases)<period//2,"Wrap count")
        amps = np.array([ceil(t*MASS) for r,t in group],dtype=np.int64)
        for sign in (1,-1):
            # One source per (target, sign, shift, coordinate), never duplicate.
            c = ((sign*w[None,:]-np.array(phases)[:,None])%period).ravel()
            low = np.searchsorted(w,c-rad)
            size = np.searchsorted(w,c+rad,side="right")-low
            end = np.cumsum(size)
            if end[-1]==0:
                continue
            row = np.repeat(np.arange(len(c)),size)
            src = np.arange(end[-1])+np.repeat(low-end+size,size)
            q = row%W
            s = row//W
            dist = np.abs(w[src]-c[row])
            keep = np.ones(len(q),dtype=bool)
            if first==0:
                if sign==1:
                    keep &= ~((s==0)&(q==src))
                # At an odd m all pure 2-power terms through the last
                # available partner vanish in (F-G_m)/F.
                for i,(ratio,_) in enumerate(group):
                    t = int(ratio)
                    if ratio==t and t>=2 and (t & (t-1))==0:
                        keep &= ~((s==i)&(offset[src]%2==1)&(offset[src]*t<=MAX))
            dropped += int((~keep).sum())
            used += len(q)
            L = ell[q]
            prod_sinc = sinc_cap(L,dist)*sinc_cap(2*n-L,dist)
            # (1-.051^2/24)^(-2) < 4001/4000. No near-zero division.
            v = np.minimum(UNIT,(4001*prod_sinc+4000*UNIT-1)//(4000*UNIT))
            v[dist<=8] = UNIT
            np.add.at(tab,(q,src),amps[s]*v*keep)
    return tab,gap,used,dropped

def certificate(n,terms):
    near,entire,tail,dome = terms
    phase = [(arb(t)/5).log()*ball(H)/2 for t in COORD]
    width = windows(n)
    noise,dc = gain(n,width,phase)
    tab,g,used,dropped = kernels(width,n,phase,near)
    # Both signs and the constant term. Replace the far arc terms by
    # multiples of the maximum error, keeping the near matrix sparse in spirit.
    spare = []
    for a,v in zip(width,dc,strict=True):
        den = a*(2*n-a)
        total = 1+27/(den*g*g)
        far = 2*(1+4/(CUT*CUT)+4/(CUT*g))/den
        spare.append(2*(total*(tail+v*(1+entire))+far*(1+entire)))
    # Avoid any dependence on floating-point linear algebra. Integer
    # iteration proposes a strict supersolution, then checks it afresh.
    unit = 10**8
    mat = (tab+UNIT*MASS//unit-1)//(UNIT*MASS//unit)
    add = np.array([ceil(unit*x) for x in spare],dtype=np.int64)
    cost = np.array([ceil(MICRO*x) for x in noise],dtype=np.int64)
    need(int(mat.max())<=4*unit and max(mat.sum(axis=1)+add)<5*unit
         and min(cost)>MICRO and max(cost)<2*MICRO,"Influence scale")
    def image(x):
        need(0<=x.min() and x.max()<100*MICRO and 5*unit*100*MICRO<2**60,
             "Escaped comparison box")
        return (mat@x+add*x.max()+unit-1)//unit
    x = np.zeros(W,dtype=np.int64)
    for _ in range(256):
        x = cost+image(x)
        if np.all(cost+image(x)<=x):
            break
    v = (1001*x+999)//1000
    y = image(v)
    need(np.all(y+cost<v),"No contraction")
    rho = max(F(int(z),int(t)) for z,t in zip(y,v,strict=True))
    # Cost<=99999/100000 of remaining slack allows a finite stopping time.
    need(np.all(100000*cost<=99999*(v-y)) and min(v)>=MICRO,"No transient slack")
    rounds = {}
    for depth in (27,31,32,33,34):
        k = 0
        while rho**k>BASE/2**depth/100000:
            k += 1
        rounds[depth] = k
    sk = {q:F(int(z),MICRO) for q,z in zip(COORD,v,strict=True)}
    return sk,dict(sites=n,spacing=str(H),L=width,rounds=rounds,rate=str(rho),
                g=str(g),cut=str(CUT),limit=LIMIT,shifts=len(near),arcs=used,
                removed=dropped,tail_ticks=ceil(tail*PH),mass_ticks=ceil(entire*PH),
                box_ticks=ceil(dome*PH),max_noise_ticks=int(max(cost)),max_slack_ticks=int(max(add)),
                matrix=digest(mat.astype('<i8').tobytes()),reserve=list(map(int,add)),
                noise=list(map(int,cost)),norms=COORD,certificate=list(map(int,v)))


def prices(sk):
    c,s = angle((2,1),64)
    def amp(m):
        return sk[m]*scale(F(m,5))
    S = amp(25)/(2*abs(c))
    X = F(5,2)*(2*amp(125)+8*abs(6*c*c-1)*S)/abs(2*c*c-1)
    inside = {5:(S+X)/2}
    outside = {}
    for p,z in split().items():
        if p==5:
            continue
        d,t = angle(z,64)
        diff = 4*abs(s/t)*amp(p)+20*X
        if 5*p<=MAX:
            total = (amp(5*p)+abs(c)*(4*amp(p)+20*abs(t/s)*S))/abs(d)
            inside[p] = (diff+total)/2
        else:
            outside[p] = diff
    need((len(inside),len(outside))==(74,233),"Task coverage")
    return inside,outside


def predict(n,terms):
    sk,proof = certificate(n,terms)
    ii,oo = prices(sk)
    rows = {p:dict(required=price(a),multiplier=str(a)) for p,a in {**ii,**oo}.items()}
    results = {}
    for title,task,b in (("pairs",ii,27),("contrasts",oo,31)):
        p = max(task,key=task.get)
        results[title] = dict(prime=p,depth=price(task[p]),bound=str(task[p]*BASE/2**b))
    table = {}
    for b in range(31,35):
        sizes = {}
        for p,a in oo.items():
            room = EPS-BASE*a/2**(b+1)
            if room>0:
                sizes[p] = ceil(2/room)
        if len(sizes)==233:
            bits = (prod(sizes.values())-1).bit_length()
            table[b] = dict(bits=bits,sizes=sizes,additional_precision=n*b,
                            bound=str(max(F(2,k)+BASE*oo[p]/2**(b+1) for p,k in sizes.items())))
    return dict(design=proof,rows=rows,table=table,**results)


def run():
    ctx.prec,ctx.threads = 192,1
    terms = series()
    attempts = []
    for n in OPTIONS:
        result = predict(n,terms)
        attempts.append(dict(n=n,pairs=result["pairs"],contrasts=result["contrasts"]))
        print(n,[(k,v["prime"],v["depth"],float(F(v["bound"]))) for k in
              ("pairs","contrasts") for v in [result[k]]],
              [z["bits"] for z in result["table"].values()],flush=True)
        if result["pairs"]["depth"]<=27 and result["contrasts"]["depth"]<=31:
            break
    return dict(attempts=attempts,**result)


if __name__=="__main__":
    write = mode()
    parents = ("PLAN258.md","thin258.py","residual257.py","frame257.py","limits257.py",
               "atlas256.py","audit257.json","bridge256.py","transfer252.py")
    src = {name:digest(lock(name)) for name in parents}
    save("thin258.json",encoded(dict(inputs=src,**run())),write)
