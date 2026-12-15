"""Recover a finite real wave up to scale from magnitudes at two damping settings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh phase256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from math import gcd
from pathlib import Path
from random import Random
from flint import arb,arb_mat,ctx

from atlas256 import norms,MAX
from peel227 import need,encoded,save,digest,mode,lock

SIG = (4,5)


def relevant(S,L,H):
    # Only the outer two rows of the ratio table enter the recursion.
    return sorted({q for a in S for q in (F(a,L),F(H,a))},reverse=True)


def pairs(r,S,H):
    a,b = r.numerator,r.denominator
    return [(m*a,m*b) for m in range(1,H//a+1) if m*a in S and m*b in S]


def recover(S,H,read,scalar):
    # read(s,r) is ratio r's cosine amplitude (half if r>1),
    # multiplied by r^(s/2). Each slice may have its own gain.
    L = min(S)
    need(H in S,"Endpoint")
    S = {n for n in S if n<=H}
    x,y = {H:scalar(1)},{L:scalar(1)}
    R = F(H,L)
    base = {s:read(s,R) for s in SIG}
    count = Counter()
    for r in relevant(S,L,H)[1:]:
        other = []
        newx = newy = None
        for a,b in pairs(r,S,H):
            if b==L:
                newx = a
            elif a==H:
                newy = b
            else:
                need(a in x and b in y,"Order")
                other.append((x[a]*y[b],F(L,b)))
        need(newx is not None or newy is not None,"Unused equation")
        def residual(s):
            return read(s,r)/base[s]-sum(z*scalar(q**s) for z,q in other)
        t = r/R
        count["products"] += len(other)
        if newx is None:
            y[newy] = residual(4)/scalar(t**4)
            count["single"] += 1
        elif newy is None:
            x[newx] = residual(4)
            count["single"] += 1
        else:
            # u + t^4 v = A, u + t^5 v = B. 0 < t < 1.
            a,b = residual(4),residual(5)
            v = (a-b)/scalar(t**4*(1-t))
            x[newx],y[newy] = a-v*scalar(t**4),v
            count["double"] += 1
    need(x.keys()==y.keys()==S,"Coverage")
    return y,count


def size(S):
    # Reduced fraction encoding, injective since the denominator <= MAX.
    code = set()
    for i,a in enumerate(S):
        for b in S[:i+1]:
            d = gcd(a,b)
            code.add((a//d)*(MAX+1)+b//d)
    return len(code)


def dense(S):
    # Exact grouped-product verification. No claim to have performed
    # the large time-domain inversion. Use all 1268 modes, including
    # zeros, and a second case with a missing top part of the support.
    rng = Random(256256)
    out = []
    for bound in (len(S),len(S)-11,2,1):
        z = {n:(rng.randint(-7,7) if j<bound else 0) for j,n in enumerate(S)}
        z[min(S)] = 3
        if bound>1:
            z[S[bound-1]] = -5
        H = max(n for n in S if z[n])
        # The largest ratio with nonzero product has just one active term.
        def measure(s,r):
            weights = [F(z[a]*z[b],b**s) for a,b in pairs(r,all_n,H)]
            return sum(weights)*F(11 if s==4 else 23,5)
        all_n = set(S)
        rec,cost = recover(S,H,measure,F)
        need(all(rec.get(n,0)==F(z[n],3) for n in S),"Dense ratios")
        out.append(dict(top=H,operations=cost,nonzero=sum(bool(v) for v in z.values()),
                        normalized=digest(encoded([str(rec.get(n,0)) for n in S]))))
    return out


def ball(x):
    return arb(x.numerator)/x.denominator


def sparse(z):
    # End-to-end on a small support, from time-domain magnitude
    # samples with unrelated gains to interval-certified signed ratios.
    S = sorted(z)
    ratios = sorted({F(a,b) for a in S for b in S if a>=b})
    D = len(ratios)
    times = [F(i,2) for i in range(D)]
    f = {r:ball(r).log()/2 for r in ratios}
    mat = arb_mat([[(ball(t)*f[r]).cos()*(1 if r==1 else 2) for r in ratios] for t in times])
    inverse = mat.inv()
    charges = {}
    for s in SIG:
        samples = []
        for t in times:
            u,v = arb(0),arb(0)
            for n,a in z.items():
                amp = ball(a)/arb(n).sqrt()**s
                angle = ball(t)*arb(n).log()/2
                u += amp*angle.cos()
                v -= amp*angle.sin()
            power = u*u+v*v
            need(power>0,"Log singularity")
            samples.append(power.log()/2+ (17 if s==4 else -31))
        centered = arb_mat([[((q-samples[0])*2).exp()] for q in samples])
        coeff = inverse*centered
        charges[s] = {r:coeff[j,0]*ball(r).sqrt()**s for j,r in enumerate(ratios)}
        need(not charges[s][max(ratios)].contains(0),"Unknown endpoint")
    read = lambda s,r: charges[s][r]
    y,count = recover(S,max(S),read,ball)
    for n in S:
        need(y[n].contains(ball(z[n]/z[S[0]])) and y[n].rad()<arb(10)**-20,"Time inversion")
    return y,dict(modes=S,ratios=D,readings=2*D,operations=count,places=20)


def controls():
    # With only s=4 the damped vectors (1,2) and (2,1) have
    # identical powers at every time and different undamped ratios.
    a,b = (1,2),(2,1)
    power = lambda w:(w[0]**2+w[1]**2,2*w[0]*w[1])
    def visibility(w):
        r = F(w[1],w[0])
        return r*r/(1+r*r)**2
    need(power(a)==power(b) and visibility(a)==visibility(b),"One slice")
    # Multiplying the second frequency by 1/sqrt(2) at sigma 5
    # breaks this ambiguity. Compare squared half modulation depths.
    u,v = (F(w[1]**2,2*w[0]**2) for w in (a,b))
    need(u/(1+u)**2!=v/(1+v)**2,"Two slices")
    return dict(damped=a,alternative=b,harmonic=power(a),ratios=["8","2"],
                second=[str(i/(1+i)**2) for i in (u,v)])


def run():
    ctx.prec,ctx.threads = 1024,1
    S = norms()
    n = size(S)
    tests = []
    for values in ({5:1,10:8},{5:1,10:2},{5:3,10:0,13:-2,20:1,25:4,50:-3},
                   {5:1,10:2,25:-4,61:2,125:7,305:-1}):
        _,info = sparse({n:F(a) for n,a in values.items()})
        tests.append(info)
    return dict(dim=len(S),distinct=n,sites=2*n,dense=dense(S),time=tests,
                ambiguity=controls(),precision=ctx.prec)


if __name__=="__main__":
    write = mode()
    result = run()
    pins = {"atlas256.py":digest(lock("atlas256.py")),
            "phase256.py":digest(Path(__file__).read_bytes())}
    print(result["dim"],result["distinct"],result["dense"][0],result["time"])
    save("phase256.json",encoded(dict(inputs=pins,**result)),write)
