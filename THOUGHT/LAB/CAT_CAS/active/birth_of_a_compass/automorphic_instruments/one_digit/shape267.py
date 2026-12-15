"""Evaluate the translated polygon limit and pay the nonlinear remainder.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shape267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import factorial
from flint import arb,acb
from geom267 import N,extremal
from joint266 import Family,grade,read,kernel,verify,UNIT,ball,E
from double261 import bounds
from grade254 import load
from peel227 import save,mode,need,digest,encoded,lock

SRC = tuple("""
PLAN267.md device267.json geom267.py shape267.py joint266.py codec265.py
prices264.py angle264.py jet263.py fan262.py sites262.py offer262.py
double261.py grade254.py peel227.py
""".split())
OLD = 35808667
HALF = 31013999


def up(x):
    return bounds(x,UNIT)[1]


def round_checked(x):
    n = int((x.mid()+arb(1)/2).floor().unique_fmpz())
    need(abs(x-n)<1,"Rounding radius")
    return n


def normal(k):
    a = arb.pi()*k/256
    return [round_checked(N*u) for u in (a.cos(),a.sin())]


def interp(f):
    # P_v = U_v/(F0/z^2). Coefficients of 1/(F0/z^2).
    a = [sum(t*(-f.f[j])**(h+2) for j,t in f.a.items())/factorial(h+2)
         for h in range(4)]
    b = [1/a[0]]
    for h in range(1,4):
        b.append(-sum(a[i]*b[h-i] for i in range(1,h+1))/a[0])
    mid = (f.f[min(f.ps)]+f.f[max(f.ps)])/2
    def g(h):
        return sum(b[h-i]*(-mid)**i/factorial(i) for i in range(h+1))
    pairs = []
    for k in (2,3):
        slope = -g(k-1)
        alpha = g(k)-slope*mid-slope*a[1]/a[0]
        beta = -slope*a[0]
        pairs.append((alpha,beta))
    return pairs


def nonlinear(m,amp,linear):
    # Bound individual moments for every v in the unit box.
    # Remainder beyond order six uses |U_v/F0| < .1 on |z|=.2.
    P = m.prior
    need(P[1]/2<arb(1)/100,"Normal rounding budget")
    prod = P
    pieces = []
    for n in range(2,7):
        prod = [sum(prod[j]*P[i-j] for j in range(i+1)) for i in range(12)]
        pieces.append(up(prod[2*n-1]/(2*n)))
    pieces.append(up(arb(1)/(10*7*10**7)*10/9))
    B = [up(t) for t in P[:4]]
    err = [up((arb(amp)/UNIT)/abs(m.f.a2)),2*linear]
    for k,(alpha,beta) in enumerate(interp(m.f),start=2):
        defect = m.affine[k][2]
        err.append(up((abs(alpha)*amp+abs(beta)*err[1])/UNIT+defect))
    # Identity: product - estimated product =
    # true first * second error + first error * true second - error product.
    cross = sum(B[i]*err[j]+B[j]*err[i]+err[i]*err[j] for i,j in ((0,3),(1,2)))
    corrected = (cross+2*UNIT-1)//(2*UNIT)
    return dict(prior=B,errors=err,pieces=pieces,quadratic=corrected,
                plain=sum(pieces),after=corrected+sum(pieces[1:]))


def instrument(device):
    m = Family()
    ids,angles,rows,_ = read(m,**device)
    bill,lines = verify(m,ids,rows[:5],list(zip(angles,rows[5:],strict=True)))
    axes = [32,128,224]+angles
    need(sorted(lines)==sorted(axes) and len(ids)==92,"Dictionary")
    N0 = [normal(k) for k in axes]
    return m,ids,axes,rows,N0,[lines[k] for k in axes],bill


def run(device):
    m,ids,axes,rows,A,widths,bill = instrument(device)
    cert = grade(m,kernel(m.f),**device)
    mixed = cert["methods"]["joint"]
    need(cert["summary"]["joint"]==mixed["separate"]==62022429,"Diameter")
    # Pair-difference width for the translated linear strips and for
    # actual nonlinear differences, respectively. The latter has no
    # computed absolute center. One tick here covers normal rounding.
    a = [2*(w+2) for w in widths]
    b = [mixed["strips"][k]+cert["summary"]["higher"]+1 for k in axes]
    full = [extremal(A,v) for v in (a,b)]
    linear = full[0]["upper"]
    caps,_ = m.strips(ids,rows[:5])
    amp = up((arb((caps[8]+1)**2+(caps[9]+1)**2)).sqrt()/UNIT)
    report = nonlinear(m,amp,linear)
    plain = linear+report["plain"]+2
    corrected = linear+report["after"]+2
    need(sum(report["prior"][:2])<UNIT//100 and max(plain,corrected)<UNIT//100,
         "Response range")
    summary = dict(linear=linear,mixed=full[1]["upper"],plain=plain,corrected=corrected,
                   passes=corrected<OLD,half=corrected<HALF,amp=amp)
    print("Translated projection theorem",summary,flush=True)
    return dict(summary=summary,angles=axes,normals=A,linear=a,mixed=b,
                reports=full,nonlinear=report,ids=digest(encoded(ids)),unit=UNIT)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("shape267.json",encoded(dict(inputs=src,**run(load("device267.json")))),write)
