"""Two-term locator with full series checks on disks. Use exact.py in replay mode.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from math import log,isfinite,tau
import sys,cmath
from flint import arb as R,acb as C,ctx
building="--check" not in sys.argv
if building:
    sys.argv.append("--check")
import exact as e
from fractions import Fraction as Q
ctx.prec=224
ctx.threads=1
def real(a):
    return R(a.numerator)/a.denominator
def disk(I):
    return R(I[0]).union(R(I[1]))/e.S
data=[(n,disk(c)*real(v),u) for n,c,v,u in e.terms]
rows={"4":(1,0,0),"8":(0,0,1),"complex":(1,1,0),"kill5":(Q(14,25),0,1)}
e.must(rows["complex"]==(1,1,0),"complex quadrature")
def coeff(key):
    a,b,d=rows[key]
    p=13 if key=="kill5" else 5
    vec=[]
    for n,c,u in data:
        if n==5 and p==13:
            e.must(u==Q(-14,25),"cancellation")
            continue
        vec.append((n,c*C(real(a+d*u),real(b*u)),(R(n)/p).log()/2))
    vec=sorted(vec,key=lambda v:v[0])
    if key=="complex":
        e.must(all(c.imag.overlaps(c.real*real(u)) for (_,c,_),(_,_,u) in zip(vec,sorted(data,key=lambda r:r[0]),strict=True)),"phase")
        e.must(not vec[0][1].imag.contains(0),"complex row")
    return vec
def finite(vec):
    return [(complex(float(c.real.mid()),float(c.imag.mid())),float(f.mid())) for _,c,f in vec]
def newton(vec,k):
    (a,_),(b,d)=vec[:2]
    r=-b/a
    start=complex(log(abs(r)),cmath.phase(r)%tau+k*tau)/d
    w=start
    for j in range(12):
        if not (w.real>4.5 and isfinite(abs(w))):
            return start,None
        g=h=0j
        for c,f in vec:
            t=c*cmath.exp(-f*w)
            g+=t
            h-=f*t
        if not h:
            return start,None
        w-=g/h
    return start,w
rad=R("0.02")
def tail(s,p):
    alpha=(s-1)/2
    # For the remaining primes above 484 include all integers.
    rem=4*(1+R(1)/484)/(1-R(484)**(-alpha))*R(484)**(1-alpha)/(alpha-1)
    for q in e.primes:
        if q>484:
            break
        t=R(q)**(-alpha)
        rem+=4*(1+R(1)/q)*t**9/(9*(1-t))
    # Scale each mode by (p/n)^(w/2). Its maximum uses the left edge.
    return 2*rem*R(p)**(s/2)
def evaluate(vec,w):
    g=h=C(0)
    b=R(0)
    for n,c,f in vec:
        t=c*(-f*w).exp()
        g+=t
        h-=f*t
        b+=abs(t)*(f*rad)**2*(f*rad).exp()/2
    return abs(g),abs(h)*rad,b,tail(w.real-rad,vec[0][0])
def record(name,k):
    v=coeff(name)
    a,w=newton(finite(v),k)
    row=dict(name=name,k=k,seed=[a.real,a.imag],passed=False)
    if w is None or w.real<=4.52 or not isfinite(abs(w)):
        row["exit"]=True
        return row
    xy=[format(z,".12f") for z in (w.real,w.imag)]
    x=C(*map(R,xy))
    e.must(x.real-rad>R("4.5"),"domain")
    g,h,b,t=evaluate(v,x)
    test=h-g-b-t
    c="8" if name=="4" else "4"
    j,l,m,f=evaluate(coeff(c),x)
    other=j-l-m-f
    row.update(center=xy,passed=bool(test>0),linear=h.str(16),residual=g.str(16),second=b.str(16),
               tail=t.str(16),margin=test.str(16),other=c,other_margin=other.str(16),
               other_excluded=bool(other>0))
    print(name,k,xy,"one",row["passed"],"other",row["other_excluded"])
    return row
out=[]
for name in rows:
    seen=[]
    for k in range(4):
        v=record(name,k)
        if v["passed"]:
            z=C(*map(R,v["center"]))
            v["distinct"]=all(abs(z-u)>2*rad for u in seen)
            if v["distinct"]:
                seen.append(z)
        out.append(v)
print("certificates",sum(r["passed"] for r in out),"distinct per row",sum(r.get("distinct",False) for r in out))
p=e.Path("disks.json")
if building:
    with p.open("x") as f:
        f.write(e.json.dumps(out,indent=1)+"\n")
else:
    e.must(e.json.loads(p.read_text())==out,"disk drift")
