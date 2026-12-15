"""Construct a double zero and two rotated simple pairs sharing one exact integer packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh double261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import factorial
from pathlib import Path
import os
import numpy as np
from flint import arb,acb,arb_mat,ctx

from boundary260 import coefficients_at_origin
from atlas256 import angle,split,MAX
from frame257 import ball
from posterior260 import E,nearest,N
from observer258 import SCALE
from thin258 import H
from peel227 import need,lock,digest,mode,save,encoded

SRC = ("CLUSTERPLAN261.md","double261.py","boundary260.py","bridge256.py",
       "atlas256.py","posterior260.py","observer258.py","frame257.py",
       "thin258.py","transfer252.py")
X,Y = F(3,4),F(10)
Q = 4549
GAIN = 2*10**9
D = GAIN*E
UNIT = 10**15


def cache():
    return Path(os.environ["TMPDIR"])/"common261.i8"


def bounds(z,k=UNIT):
    return [int((k*z).lower().floor().unique_fmpz()),int((k*z).upper().ceil().unique_fmpz())]


def system():
    # Use an exact solution specified by this formula. Decimal weights
    # are diagnostic enclosures and never substituted into the model.
    ctx.prec,ctx.threads = 256,1
    base,_ = coefficients_at_origin()
    anchor = angle((2,1),64)[1]/5
    allowed = {p:2*angle(z,64)[1]/anchor for p,z in split().items() if 2*p>MAX}
    need(len(allowed)==139 and Q in allowed and not set(base)&set(allowed),"Outer support")
    freq = {m:(arb(m)/5).log()/2 for m in base|allowed}
    z = acb(ball(X),ball(Y))
    v = {m:ball(t)*(-z*freq[m]).exp() for m,t in (base|allowed).items()}
    def row(x,y):
        return [x.real,x.imag,y.real,y.imag]
    fixed = sum(v[m] for m in base)
    slope = -sum(v[m]*freq[m] for m in base)
    m = arb_mat([row(v[p],-v[p]*freq[p]) for p in allowed]).transpose()
    b = arb_mat([row(-fixed,-slope)]).transpose()
    gram = m*m.transpose()
    need(gram.det()>0,"Full row rank")
    coeff = m.transpose()*gram.solve(b)
    x = {p:coeff[j,0] for j,p in enumerate(allowed)}
    need(max(map(abs,x.values()))<1 and 0<D<F(1,5000),"Interior")
    center = {m:v[m] for m in base}|{p:v[p]*x[p] for p in allowed}
    need(sum(center.values()).contains(0) and
         sum(t*freq[m] for m,t in center.items()).contains(0),"Jet arithmetic")
    return center,freq,v[Q],x,gram.det()


def remainder(c,f,r):
    # Divide the norm of the cubic and higher terms by |w|^2.
    # Use signed coefficients through 9 and a positive tail from 10.
    powers = sum(abs(sum(v*(-f[m])**k for m,v in c.items()))*r**(k-2)/factorial(k)
                 for k in range(3,10))
    tail = sum(abs(v)*f[m]**10*(r*f[m]).exp() for m,v in c.items())
    return powers+tail*r**8/factorial(10)


def certify(c,f,v,x,det):
    unit = lambda a,b:arb(a)/b
    amp = abs(sum(u*f[m]**2 for m,u in c.items())/2)
    ratio = abs(v)/amp
    r = (ball(D)*ratio).sqrt()
    need(amp>unit(32,10) and unit(244,1000)<ratio<unit(245,1000)
         and r<unit(6,1000),"Splitting")
    # For any 0<d<=D let r_d^2=d*ratio, u_d^2=-d*V/A.
    # The two signed comparators have roots +/-u_d and +/-i*u_d.
    small,big = unit(1,100),unit(5,100)
    s = remainder(c,f,small)/amp
    motion = (small*f[Q]).exp()-1
    theta = unit(4,100)
    need((1+theta)*r<small and s*(1+theta)**2+motion<theta*(2-theta),
         "Each displaced root is simple")
    large = remainder(c,f,big)
    floor = (amp-large)*big**2-ball(D)*abs(v)*(big*f[Q]).exp()
    factor = floor/(big+(1+theta)*r)**2
    need(floor>0 and factor>2,"Two zeros and nonvanishing quadratic factor")
    # Verify all common-log inequalities for all sensor times.
    mass = sum(abs(u)*(-f[m]*ball(7-X)).exp() for m,u in c.items() if m!=5)
    sensor = abs(v)*(-f[Q]*ball(7-X)).exp()
    need(mass+ball(D)*sensor<unit(1,100) and
         sensor*GAIN<unit(99,100) and
         ball(D)*sensor/unit(99,100)+unit(1,2*SCALE)<ball(E),"Noise overlap")
    need(big<ball(min(X-F(1,2),6-X,F(2523,200)-Y,Y-F(87,200))),
         "Rectangle")
    return dict(det=bounds(det),weights={p:bounds(t) for p,t in x.items()},
                amplitude=bounds(amp),ratio=bounds(ratio),radius=bounds(r),
                remainder=bounds(s),motion=bounds(motion),
                relative_debit=bounds(s*(1+theta)**2+motion),reserve=bounds(theta*(2-theta)),
                clearance=bounds(floor),factor=bounds(factor),mass=bounds(mass),
                minimum_distance=bounds((arb(2).sqrt()-2*theta)*r),
                sensor24=bounds(sensor,10**24))


def packet(c,f,v):
    # One borrower sees only this integer column. Unknown gain one.
    # Directly check all three analytic waves on each charged site.
    out = []
    worst = [0,0,0]
    for j in range(N):
        z = acb(ball(7-X),ball(j*H-Y))
        center = sum(a*(-f[m]*z).exp() for m,a in c.items())
        delta = ball(D)*v*(-f[Q]*z).exp()
        tick = nearest(abs(center).log()*SCALE)
        for k,u in enumerate((center,center+delta,center-delta)):
            err = abs(abs(u).log()-arb(tick)/SCALE)
            need(err<ball(E),"No common integer")
            worst[k] = max(worst[k],bounds(err,10**24)[1])
        out.append(tick+SCALE)
    need(max(map(abs,out))<4*SCALE,"Tape range")
    raw = np.array(out,dtype="<i8").tobytes()
    if not cache().exists():
        with cache().open("xb") as s:
            s.write(raw)
    need(not cache().is_symlink() and cache().read_bytes()==raw,"Tape replay")
    return dict(sites=N,sha256=digest(raw),unit=10**24,errors=worst)


def run():
    c,f,v,x,d = system()
    report = certify(c,f,v,x,d)
    result = packet(c,f,v)
    print("Gram",report["det"],"leading",report["amplitude"],"factor",report["factor"])
    print("Three worlds",result,flush=True)
    return dict(origin=[str(X),str(Y)],prime=Q,gain=GAIN,shift=str(D),
                unit=UNIT,proof=report,packet=result)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("double261.json",encoded(dict(inputs=src,**run())),write)
