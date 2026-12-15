"""Odd spatial inversion at 308 pairs. Integer matrices and uniform error payment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
from fractions import Fraction as F
from math import prod,isqrt
from flint import arb,acb,ctx,fmpz_mat

from bridge256 import powers
from transfer252 import angle
from frame257 import ball
from peel227 import need

Q=10**13
D=10**7
J=(0,113)
MODES=[(a,b) for a in range(2,29) for b in range(1,a) if a*a+b*b<=784]
M=[a*a+b*b for a,b in MODES]
N=sorted(set(M))
RINGS=[(F(h,100),F(57*k,1000)) for h in (52,61) for k in range(1,12)]


def up(z):
    return int(z.upper().ceil().unique_fmpz())


def down(z):
    return -up(-z)


def fixed(z):
    x=z*Q
    v=int((x.mid()+arb(1)/2).floor().unique_fmpz())
    need(abs(x-v)<1,"Cannot quantize")
    return v


def norm(x,y):
    v=x*x+y*y
    a=isqrt(v)
    return a+int(a*a<v)


def cap(a,b):
    l=prod(t+1 for t in powers(a,b).values())
    need(l==prod(t+1 for t in powers(a,-b).values()),"Conjugates")
    return 1 if (a,b)==(2,1) else 10*l


def gas():
    # Full prefix of both requested complex measurements.
    den=angle((2,1),64)[1]
    need(abs(den)>F(98,100),"Anchor angle")
    rows=[]
    for j in J:
        vals=[]
        for (a,b),m in zip(MODES,M,strict=True):
            t=acb(-arb(7)/2,-arb(87*j)/200)*(arb(m)/5).log()
            v=ball(angle((a,b),64)[1]/den)*t.exp()
            vals.append((fixed(v.real),fixed(v.imag)))
        rows.append(vals)
    # All orbit coefficients above 28 through radius 68, then all higher shells.
    mid=arb(0)
    for a in range(2,69):
        for b in range(1,a):
            m=a*a+b*b
            if 784<m<=4624:
                mid+=cap(a,b)*abs(ball(angle((a,b),64)[1]/den))*(arb(5)/m)**3*(arb(5)/m).sqrt()
    tail=15*125*arb(5).sqrt()/ball(F(98,100))*(arb(1)/(2*67**4)+arb(1)/(5*67**5))
    return rows,up(Q*mid),up(Q*tail)


def omitted():
    # Radius h >= 28. Height >= .52, each basis <= 2 and both heights sum < 3.
    # Fourier contour d=pi/2-1. Gaussian prefactor bounded by one.
    t=2*arb.pi()*ball(F(52,100))*arb(1).sin()
    need(t*28>arb.pi()/2,"Gaussian")
    first=6*15*57*29*(51-28*t).exp()
    ratio=arb(59*30)/(57*29)*(-t).exp()
    need(0<ratio and ratio<1,"Shell decay")
    return up(Q*first/(1-ratio))


def setup():
    # Fixed geometry and a common analytic derivative bound for all r in [28,51].
    ctx.prec,ctx.threads=288,1
    bounds=[cap(*z) for z in MODES]
    shifts=[F(1,20),F(1,5),F(1,2),F(9,10),F(5,4)]
    shifts=[(ball(t),ball(t).sin(),(51*ball(t)).exp()) for t in shifts]
    def part(y,p):
        def derivative(x):
            charges=[]
            for s,sn,ex in shifts:
                v=x*sn
                z=ex*(-v).exp()*(s*(arb.pi()/(2*v)).sqrt()+1/v)
                charges.append(up(Q*z))
            return min(charges)
        xs={m:2*arb.pi()*arb(m).sqrt()*ball(y) for m in N}
        dr={m:derivative(x) for m,x in xs.items()}
        spatial=[]
        for j in range(14):
            t=arb.pi()*(2*j+1)/112
            a,b=2*arb.pi()*ball(p)*t.cos(),2*arb.pi()*ball(p)*t.sin()
            sa=[(a*i).sin() for i in range(29)]
            sb=[(b*i).sin() for i in range(29)]
            L=[fixed(ball(y)*(sa[u]*sb[v]-sa[v]*sb[u])) for u,v in MODES]
            delta=sum((abs(x)+1)*dr[m]*c for x,m,c in zip(L,M,bounds,strict=True))
            spatial.append((L,delta))
        return xs,spatial
    rows=[]
    for h,r in RINGS:
        d=h*h+r*r
        need(F(52,100)<=h<h/d and h+h/d<3,"Heights")
        rows.append((part(h,r),part(h/d,r/d)))
    return bounds,rows


def matrix(geometry,r):
    bounds,rows=geometry
    ctx.prec,ctx.threads=288,1
    center=ball(F(r))
    need(center-1/arb(D)>28 and center+1/arb(D)<51,"Seed range")
    scale=(arb.pi()*center/2).exp()
    order=acb(0,center)
    def at(x):
        if x>105:
            # The same shifted Gaussian bound used in omitted().
            need((51-105*arb(1).sin()).exp()*Q<1,"Spatial truncation")
            return 0
        z=acb(x).bessel_k(order)
        need(z.imag.contains(0),"Real kernel")
        return fixed(z.real*scale)
    out=[]
    paid=[]
    tail=omitted()
    for (X,P),(Y,R) in rows:
        A={m:at(x) for m,x in X.items()}
        B={m:at(x) for m,x in Y.items()}
        # For two products of rounded integers the errors in Q^2 units
        # are <= |L| + |K| + 1 each. Keep all products as exact integers.
        common=sum((abs(A[m])+abs(B[m])+2)*c for m,c in zip(M,bounds,strict=True))
        for (l,dl),(v,dv) in zip(P,R,strict=True):
            out.append([x*A[m]+y*B[m] for x,y,m in zip(l,v,M,strict=True)])
            fee=common+sum((abs(x)+abs(y))*c for x,y,c in zip(l,v,bounds,strict=True))
            paid.append((fee*D+dl+dv+D*Q-1)//(D*Q)+tail)
    need(len(out)==308,"Inversion pair count")
    return fmpz_mat(out),paid


def project(gas_row,price,A,paid,caps,unit):
    # Price entries are arbitrary signed integers from the untrusted search.
    need(len(price)==2 and all(len(v)==308 and all(type(x)==int for x in v)
         for v in price),"Dual width")
    re,im=(fmpz_mat(price)*A).tolist()
    med=unit*Q
    v=[(a*med-int(x),b*med-int(y)) for (a,b),x,y in zip(gas_row,re,im,strict=True)]
    u=norm(*v[0])
    leak=sum(norm(x,y)*c for (x,y),c in zip(v[1:],caps[1:],strict=True))
    fee=sum(norm(x,y)*e for x,y,e in zip(*price,paid,strict=True))
    # Units of Q^-1. The anchor is exactly 1. Charge gas rounding on all modes.
    center=u//med
    cost=(leak+med-1)//med
    drift=(fee+unit-1)//unit
    radius=cost+drift+2*sum(caps)+2
    need(abs(caps[0])==1 and center>radius,"Zero in predicted disk")
    return dict(center=center,radius=radius,leak=cost,spatial=drift)
