"""Move a root through the fixed left boundary while keeping the magnitude data indistinguishable.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh boundary260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from flint import ctx,arb,acb
from bridge256 import generate,coefficients,angle,split
from frame257 import ball
from thin258 import BASE,MAX
from grade254 import load
from peel227 import need,encoded,save,lock,digest,mode

SRC = ("PLAN260.md","boundary260.py","bridge256.py","atlas256.py","frame257.py",
       "thin258.py","limits257.py","contour260.json","transfer252.py","stimulus260.json")
P,Q = 2357,4549
T = 10**12
X = F(1,2)
Y = F(1)
R = F(1,100)


def ticks(x):
    return [int((T*x).lower().floor().unique_fmpz()),
            int((T*x).upper().ceil().unique_fmpz())]


def coefficients_at_origin():
    # Free Gaussian prime weights. Above MAX/2, changing (x,-x)
    # introduces only the fundamental difference and no other term.
    w = dict.fromkeys(generate(260,F(0)),F(0))
    w[2,1],w[2,-1] = F(1,10),F(-1,10)
    c = coefficients(w)
    a = {m:t/c[5] for m,t in c.items() if t}
    bases = {}
    for p in (P,Q):
        i,j = split()[p]
        need(2*p>MAX and c[p]==0,"Outer line")
        bases[p] = 2*angle((i,j),64)[1]/c[5]
        for sign in (-1,1):
            d = coefficients(w|{(i,j):F(sign),(i,-j):F(-sign)})
            need(d==c|{p:bases[p]*sign*c[5]},"Single line")
    return a,bases


def build():
    a,b = coefficients_at_origin()
    phase = {m:(arb(m)/5).log()/2 for m in a|b}
    def at(m):
        return (-acb(ball(X),ball(Y))*phase[m]).exp()
    orig = {m:ball(v)*at(m) for m,v in a.items()}
    p,q = (ball(b[m])*at(m) for m in (P,Q))
    def det(x,y):
        return x.real*y.imag-y.real*x.imag
    den = det(p,q)
    need(abs(den)>1,"Independent real directions")
    def solve(z):
        return det(z,q)/den,det(p,z)/den
    x,y = solve(-sum(orig.values()))
    center = orig|{P:x*p,Q:y*q}
    slope = -sum(phase[m]*t for m,t in center.items())
    u,v = solve(slope)
    move = {P:u*p,Q:v*q}
    need(0<BASE<=F(1,100000) and abs(slope)>2 and
         max(abs(x),abs(y))<1 and max(abs(u),abs(v))<1,"Interior")
    need(sum(center.values()).contains(0) and (sum(move.values())-slope).contains(0),
         "Prescribed jet")
    r,e = ball(R),ball(BASE)
    # The full disk extends left to .48. Pay for that growth even
    # when proving facts only about the right half.
    def bound(terms,order,sigma):
        return sum(abs(t)*phase[m]**order*((ball(X)-sigma)*phase[m]).exp()
                   for m,t in terms.items())
    m2 = bound(center,2,ball(X)-2*r)
    m1 = bound(move,1,ball(X)-2*r)
    need(e<r/2 and r*m2+e*m1<abs(slope)/2,"Dominant linear term")
    sensor = bound(move,0,7)
    nonconstant = bound({m:t for m,t in center.items() if m!=5},0,7)
    need(nonconstant+e*sensor<arb(38)/100 and sensor<arb(62)/100,
         "Common data at all times")
    stats = dict(x=ticks(x),y=ticks(y),u=ticks(u),v=ticks(v),
                 determinant=ticks(den),slope=ticks(abs(slope)),curvature=ticks(m2),
                 motion=ticks(m1),debit=ticks(r*m2+e*m1),
                 sensor=ticks(sensor),nonconstant=ticks(nonconstant),support=len(center))
    return center,phase,bound(center,1,ball(X)),e*bound(move,0,ball(X)),stats


def indent(center,phase,speed,variation):
    # CCW rectangle with the open right half-disk removed around z0.
    # Direct exponential sums, no truncated series or clock reconstruction.
    f = load("contour260.json")
    l,h,b,t = map(F,f["box"])
    need(l==X and b<Y-2*R<Y+2*R<t and l+2*R<h,"Contour")
    def z(x,y):
        return acb(ball(x-X),ball(y-Y))
    vertices = [z(X,Y-2*R),z(l,b),z(h,b),z(h,t),z(l,t),z(X,Y+2*R)]
    count = 0
    spare = None
    arg = arb(0)
    def path(at,length):
        def value(k):
            w = at(k)
            return sum(v*(-phase[m]*w).exp() for m,v in center.items())
        def visit(a,b,k,span):
            nonlocal count,spare,arg
            mid = (a+b)/2
            margin = abs(value(mid))-speed*span/2-variation
            if margin>0:
                diff = (value(b)/value(a)).arg()
                if abs(diff)<arb.pi():
                    arg += diff
                    count += 1
                    v = ticks(margin)[0]
                    spare = v if spare is None else min(spare,v)
                    return
            need(k<30,"Indentation not separated")
            visit(a,mid,k+1,span/2)
            visit(mid,b,k+1,span/2)
        visit(F(0),F(1),0,length)
    for a,d in zip(vertices[:-1],vertices[1:],strict=True):
        path(lambda j:a+(d-a)*ball(j),abs(d-a))
    path(lambda j:2*ball(R)*acb(0,arb.pi()*ball(X-j)).exp(),2*ball(R)*arb.pi())
    n = (arg/(2*arb.pi())).unique_fmpz()
    need(n is not None and n>=0 and spare>0,"Common count")
    return dict(leaves=count,margin=spare,variation=ticks(variation),common=int(n))


def run():
    ctx.prec,ctx.threads = 192,1
    center,phase,speed,variation,stats = build()
    region = indent(center,phase,speed,variation)
    n = region["common"]
    print("Opposite rectangle counts",n,n+1,"tangent disk",0,1)
    # A single rounded center log is an admissible reply in each world.
    # Outside this depth range only the real-valued noise channel is claimed.
    scale = load("stimulus260.json")["scale"]
    k = 0
    while F(1,2*scale)+(BASE/2**k)*F(stats["sensor"][1],T)*F(100,62)<BASE/2**k:
        k += 1
    need(k>27 and scale==10**18,"Tape model")
    return dict(unit=T,base=str(BASE),primes=[P,Q],center=[str(X),str(Y)],radius=str(R),
                stats=stats,indent=region,rounded_through=k-1,
                counts=dict(plus=[n,0],minus=[n+1,1]))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("boundary260.json",encoded(dict(inputs=src,**run())),write)
