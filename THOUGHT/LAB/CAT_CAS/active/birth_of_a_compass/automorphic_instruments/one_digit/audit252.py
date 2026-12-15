"""Independently test all dyadic noise tiers with exact secant bounds and attacks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil, isqrt, lcm
from pathlib import Path
import json

from peel227 import digest, encoded, lock, mode, need, save
from transfer252 import line,moments

U = 10**12
D = 10**27
LIMIT = 30_000_000_000
PRIMES = {13:(3,2),17:(4,1),29:(5,2)}
INPUTS = ("transfer252.py","dense251.txt","sealed252.json","grades252.json","precision252.json",
          "precision252.py","refine252.json","refine252.py","grade252.py")


def angle(a,b):
    for _ in range(6):
        a,b = a*a-b*b,2*a*b
    d = isqrt(a*a+b*b)
    need(d*d==a*a+b*b,"Angular power")
    return F(a,d),F(b,d)


def norm(a):
    return sum(abs(t) for t in a)


def radical(z):
    return F(isqrt(z.numerator*U*U//z.denominator),U)


def audit(p,tape,forecast,ref,depth):
    # Shared input is only the previously rounded integer stencils.
    (a,u),(b,v) = moments()
    f,g = line(p/5),line(p)
    c,s = angle(2,1)
    d,t = angle(*PRIMES[p])
    h = t/s
    def eval4(y):
        def apply(z,bias=0):
            return F(sum(i*j for i,j in zip(z,y,strict=True))+U*bias,D)
        return apply(a,u),apply(b,v),apply(f),apply(g)

    S,Q,H,G = eval4(tape)
    rad = 2*Q-S*S
    X = radical(rad)
    T = (G+c*S*H)/d
    center = [(T+j*X*H/h)/2 for j in (1,-1)]
    need([round(z*U) for z in center]==forecast,"Different prediction")
    joint = [S.denominator*j-S.numerator*i for i,j in zip(a,b,strict=True)]
    signs = [-1 if w>=0 else 1 for w in joint]

    def certify(bits):
        eps = F(9500000,2**bits*D)
        ds,df = eps*norm(a),eps*norm(f)
        dz = eps*norm(joint)/S.denominator
        lo,hi = radical(rad-2*dz-ds*ds),radical(rad+2*dz)+F(1,U)
        need(lo>0,"Singular anchor")
        # Use the exact square-root secant k=2/(sqrt(rad')+X).
        # The L1 norm of a vector affine in k is convex on this interval.
        ks = (2/(hi+X),2/(lo+X))
        rest = abs(c/d)*ds*df+max(hi-X,X-lo)*df/abs(h)
        rest += abs(H/h)*(ks[1]*max(rad-X*X,ds*ds)/2+F(1,U))
        worst = []
        for sign,base,(l,r) in zip((1,-1),center,ref,strict=True):
            def rownorm(k):
                scale = sign*k*H/h
                A,B,C,E = (c*H/d-S*scale,scale,c*S/d+sign*X/h,1/d)
                den = lcm(*(y.denominator for y in (A,B,C,E)))
                aa,bb,cc,ee = [int(y*den) for y in (A,B,C,E)]
                return F(sum(abs(aa*i+bb*j+cc*m+ee*n)
                             for i,j,m,n in zip(a,b,f,g,strict=True)),den)
            radius = (eps*max(map(rownorm,ks))+rest+F(1,U))/2
            worst.append(ceil(max(base*U-l,r-base*U)+radius*U))
        return max(worst)

    def attack(bits):
        eps = F(9500000,2**bits)
        tape1 = [x+y*int(eps) for x,y in zip(tape,signs,strict=True)]
        need(eps.denominator==1 and max(abs(x-y) for x,y in
             zip(tape1,tape,strict=True))==eps,"Attack cost")
        m,q,j,k = eval4(tape1)
        def measure(M,A,B,C):
            gap = radical(2*A-M*M)*B/h
            total = (C+c*M*B)/d
            z = [round((total+i*gap)*U/2) for i in (1,-1)]
            return max(max(0,l-x,x-r) for x,(l,r) in zip(z,ref,strict=True))
        return dict(full=measure(m,q,j,k),anchor_only=measure(m,q,H,G),
                    target_only=measure(S,Q,j,k))

    full = certify(0)
    at = attack(0)
    need((full<=LIMIT) != (at["full"]>LIMIT),"Needs sharper decision")
    bound = certify(depth) if depth else full
    return dict(bound=bound,base=full,stress=at,one_less=attack(depth-1) if depth else None)


def refined57():
    v = json.loads(lock("refine252.json"))
    need(v["seed"]=="47.515152417" and all(digest(lock(k))==h for k,h in v["inputs"].items()),
         "Refinement provenance")
    out = {}
    for n,j in ((17,1),(29,2)):
        m,M = v["coefficients"][2*j]
        a,b = v["gaps"][j]
        out[n] = [[m+a//2,M-(-b//2)],[m+(-b)//2,M-(a//2)]]
    return out


def replay():
    tape = [list(map(int,x.split())) for x in lock("dense251.txt").splitlines()]
    predictions = json.loads(lock("sealed252.json"))["rows"]
    grades = json.loads(lock("grades252.json"))["rows"]
    original = json.loads(lock("precision252.json"))
    fixed = refined57()
    # Retrospective candidate optimum for norms 17 and 29 together only.
    extra = {2:2,26:2,43:1,48:4,57:4,68:1}
    rows = []
    for i,(packet,r,g) in enumerate(zip(tape,predictions,grades,strict=True)):
        depth = extra.get(i,0)
        scores = {}
        for p in PRIMES:
            z = r["terms"][str(p)]["primary"]["pair"]
            ref = g[str(p)]["reference"]
            if i==57 and p!=13:
                for (a,b),(c,d) in zip(ref,fixed[p],strict=True):
                    need(a<=c<=d<=b,"Unnested level 57 refinement")
                ref = fixed[p]
            v = audit(p,packet,z,ref,depth)
            old = original["rows"][i]["results"][str(p)]
            need((v["base"]<=LIMIT)==(old["shared"]["state"]=="pass"),"Secant disagreement")
            scores[str(p)] = v
        active = [scores["17"],scores["29"]]
        need(all(v["bound"]<=LIMIT for v in active),f"Insufficient depth at {i}: {active}")
        need(not depth or any(v["one_less"]["full"]>LIMIT for v in active),"No lower witness")
        rows.append(dict(extra=depth,scores=scores))
    return rows


def run(write):
    rows = replay()
    sources = {f:digest(lock(f)) for f in INPUTS}
    sources["audit252.py"] = digest(Path(__file__).read_bytes())
    print("Additional binary digits per observation, summed over levels",sum(r["extra"] for r in rows))
    for p in ("13","17","29"):
        v = [r["scores"][p] for r in rows]
        print(p,"base passes",sum(z["base"]<=LIMIT for z in v),
              "stress failures",{tag:sum(z["stress"][tag]>LIMIT for z in v)
                                  for tag in v[0]["stress"]},
              "worst at selected precision",max(z["bound"] for z in v)/U)
    save("audit252.json",encoded(dict(inputs=sources,rows=rows)),write)


if __name__=="__main__":
    run(mode())
