"""Check the folded grid independently by direct Arb interval summation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from math import isqrt
from bisect import bisect_left,bisect_right

from flint import arb,ctx
from atlas256 import MAX,angle
from bridge256 import powers
from frame257 import ball
from grade254 import load
from thin258 import series
from peel227 import need,digest,encoded,lock,save,mode


def gaussian():
    # Strip (1+i)^k by hand. Check bijections and phases point by point.
    seen = Counter()
    for a in range(2,69):
        for b in range(1,min(a-1,isqrt(MAX-a*a))+1):
            x,y,k = a,b,0
            while (x-y)%2==0:
                x,y,k = (x+y)//2,(y-x)//2,k+1
            m = x*x+y*y
            need(m*(1<<k)==a*a+b*b and angle((x,y),64)==angle((a,b),64),
                 "Phase rotation")
            for sign in (1,-1):
                fac = Counter(powers(x,sign*y))
                fac[1,1] += k
                need(fac==powers(a,sign*b),"Ramified factorization")
            u,v = sorted((abs(x),abs(y)),reverse=True)
            need(u>v>0,"Odd representative")
            seen[u,v,k] += 1
    target = Counter({(a,b,k):1 for a,b,j in seen if j==0
                      for k in range(10) if (a*a+b*b)<<k<=MAX})
    need(target==seen,"Bijection")
    return len(seen)


def direct(plan):
    # An independent interval sum. No ticked phase table, kernel lookup,
    # matrix, or mask from the integer solver is read here.
    ctx.threads,ctx.prec = 1,192
    near,mu,tail,_ = series()
    ctx.prec = 112
    norms = plan["norms"]
    v = plan["certificate"]
    r = [F(1),*sorted(near)]
    h = [arb(1)]+[ball(near[t]) for t in r[1:]]
    delta = arb(87)/200
    shifts = [delta*ball(t).log() for t in r]
    need(all(a<b for a,b in zip(shifts,shifts[1:])),"Shift order")
    waves = [delta*(arb(m)/5).log() for m in norms]
    step = min(b-a for a,b in zip(waves,waves[1:]))
    pi = arb.pi()
    cut = arb(1)/20
    need(3*cut<waves[0] and waves[-1]+cut<pi and shifts[-1]+cut<pi and
         step>ball(F(plan["g"])),"Fold or spacing")
    def K(x):
        if x.contains(0):
            return arb(1)
        return abs((ell*x/2).sin()*(j*x/2).sin() / ((x/2).sin()**2*den))
    def high(x):
        return int((x*10**8).upper().ceil().unique_fmpz())
    rate = ball(F(plan["rate"]))
    rows = []
    for q,a in enumerate(waves):
        ell = plan["L"][q]
        n = plan["sites"]
        j = 2*n-ell
        den = ell*j
        dc = (ell*a/2).sin()*(j*a/2).sin()/((a/2).sin()**2*den)
        noise = 2*min(ell,j)*abs(1-dc)
        for t in range(1,n):
            noise += 4*min(n-t,ell,j)*abs((t*a).cos()-dc)
        noise *= arb(10**6)/den
        # Every omitted arc is farther than cut by monotonicity.
        # q and 2*pi-q are the only image centers that can contribute.
        row = arb(0)
        checked = 0
        for m,(p,b) in enumerate(zip(norms,waves,strict=True)):
            cell = arb(0)
            for mirror,c in enumerate((a-b,2*pi-a-b)):
                lo = bisect_left(shifts,c-cut)
                hi = bisect_right(shifts,c+cut)
                need((lo==0 or shifts[lo-1]<c-cut) and
                     (hi==len(shifts) or shifts[hi]>c+cut),"Arc endpoint")
                for i in range(lo,hi):
                    if not i and q==m and not mirror:
                        continue
                    ratio = r[i]
                    s = ratio.numerator
                    if i and p%2 and ratio.denominator==1 and not s&(s-1) and p*s<=MAX:
                        continue
                    cell += h[i]*K(c-shifts[i])
                    checked += 1
            row += v[m]*cell
        # Rank bound uses the exact first 619 reciprocal squares.
        universal = 1+(len(waves)+16*ball(HARM)/step**2)/den
        far = 2*(1/(cut/2).sin()**2+2*(cut/2).cot()/step)/den
        row += 2*max(v)*(universal*(ball(tail)+abs(dc)*(1+ball(mu)))+
                          far*(1+ball(mu)))
        need(row<rate*v[q] and 100000*noise<99999*(v[q]-row),"Direct row "+str(norms[q]))
        rows.append([norms[q],checked,high(noise/v[q]),high(row/v[q])])
        if q%100==0:
            print("verified",q+1,flush=True)
    return rows


HARM = sum(F(1,k*k) for k in range(1,620))


def run():
    design = load("thin258.json")["design"]
    count = gaussian()
    rows = direct(design)
    return dict(gaussian=count,rows=rows,arcs=sum(r[1] for r in rows),
                rate=max(r[3] for r in rows),update=max(r[2]+r[3] for r in rows))


if __name__=="__main__":
    write = mode()
    names = ("thin258.py","thin258.json","bridge256.py","transfer252.py","audit258.py")
    src = {f:digest(lock(f)) for f in names}
    result = run()
    print({k:x for k,x in result.items() if k!="rows"})
    save("audit258.json",encoded(dict(inputs=src,**result)),write)
