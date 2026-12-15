"""Charge only the Laurent coefficients that can move a two-root midpoint.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jet263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import factorial
from flint import arb,acb
from grade254 import load,check
from sites262 import Frame
from double261 import E,ball,bounds
from opt263 import UNIT,TARGET
from peel227 import need,save,encoded,mode,digest,lock

SRC = ("JET263.md","jet263.py","challenge263.json","challenge263.py","opt263.json",
       "opt263.py","cut262.py","fan262.py","offer262.py","sites262.py","double261.py",
       "grade254.py","peel227.py")
AXES = 64
ORDER = 6
M = 2*ORDER
S = 10**18


def major(values,rays,cosine):
    # Symmetric unit cube with REAL coordinates. No independence
    # assumption on the actual extremes across jet coefficients.
    upper = max(sum(abs((u*t).real) for t in values).upper() for u in rays)
    return upper/cosine


def coefficients(f):
    rays = [acb(0,-arb.pi()*i/AXES).exp() for i in range(AXES)]
    cosine = (arb.pi()/(2*AXES)).cos()
    # Invert F_0(z)/z^2 at the exactly constructed double root.
    a = [sum(u*(-f.f[j])**(k+2) for j,u in f.a.items())/factorial(k+2) for k in range(M)]
    need((a[0]-f.a2).contains(0) and (a[1]-f.a3).contains(0) and abs(a[0])>0,"Base")
    b = [1/a[0]]
    for k in range(1,M):
        b.append(-sum(a[i]*b[k-i] for i in range(1,k+1))/a[0])
    for k in range(M):
        need(sum(a[i]*b[k-i] for i in range(k+1)).contains(int(k==0)),"Product")
    def g(k,t):
        return sum(b[k-i]*(-t)**i/factorial(i) for i in range(k+1))
    center = (f.f[min(f.ps)]+f.f[max(f.ps)])/2
    h = [f.f[p] for p in f.ps]
    x = [ball(E)*f.u[p] for p in f.ps]
    prior,affine = [],[]
    for k in range(M):
        v = [g(k,t) for t in h]
        prior.append(major([u*w for u,w in zip(x,v,strict=True)],rays,cosine))
        slope = -g(k-1,center) if k else acb(0)
        base = g(k,center)-slope*center
        rem = major([u*(w-base-slope*t) for u,w,t in zip(x,v,h,strict=True)],rays,cosine)
        # Sum l_j x_j d_j = -a2 A_d[1] - a3/a2 U_d(0).
        affine.append((abs(base-slope*a[1]/a[0]),abs(slope*a[0]),rem))
    return prior,affine


def terms(price,whole,prior,D):
    # Coefficient of degree 2n-1 after cancellation of n double poles.
    R = arb(1)/5
    b = arb(whole["ratio"])/UNIT
    q = arb(price["outer"])/UNIT
    need(0<b<1,"Log series")
    caps = [arb(2*price["speed"])/UNIT]
    prod = D
    for n in range(2,ORDER+1):
        prod = [sum(prod[k-i]*prior[i] for i in range(k+1)) for k in range(M)]
        caps.append(prod[2*n-1])
    tail = R*q*b**ORDER/(1-b)
    return dict(parts=[bounds(u,S)[1] for u in caps],
                through=[bounds(sum(caps[:n])+R*q*b**n/(1-b),UNIT)[1] for n in range(1,ORDER+1)],
                tail=bounds(tail,S)[1],ceiling=bounds(sum(caps)+tail,UNIT)[1])


def run():
    data,design = load("challenge263.json"),load("opt263.json")
    check(data["inputs"])
    check(design["inputs"])
    f = Frame()
    prior,affine = coefficients(f)
    out = []
    for t,c in zip(data["arms"],design["arms"],strict=True):
        price,whole = t["certificate"],t["uniform"]
        need(price==c["price"] and {8,9}<=set(c["summary"]["axes"]),"Prices")
        a,b = [row["width"] for row in c["linear"]["rows"][8:]]
        W = arb(a*a+b*b).sqrt()/UNIT
        V = arb(2*price["speed"])/UNIT
        direct = [W/abs(f.a2),V]+prior[2:]
        refined = [min(p.upper(),(s*W+r*V+rem).upper())
                   for p,(s,r,rem) in zip(direct,affine,strict=True)]
        plain,jet = [terms(price,whole,prior,d) for d in (direct,refined)]
        old = t["summary"]["uniform"]
        new = jet["ceiling"]
        need(new>=t["summary"]["floor"] and new<=plain["ceiling"],"Envelope")
        summary = dict(sites=t["summary"]["sites"],old=old,plain=plain["ceiling"],jet=new,
                       success=new<80000000,original=new<=TARGET)
        print("Residue test",summary,jet,flush=True)
        out.append(dict(summary=summary,initial=plain,refined=jet,
                        half_jet=[bounds(v,S)[1] for v in refined]))
    return dict(arms=out,axes=AXES,prior=[bounds(v,S)[1] for v in prior],
                unit=UNIT,parts_unit=S,order=ORDER,limit=TARGET)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("jet263.json",encoded(dict(inputs=src,**run())),write)
