"""One reader. Certify target images before asking for further amplitudes.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
import sys,json
from pathlib import Path
from functools import cache
from hashlib import sha256
from flint import ctx,arb,acb,arb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_reflection"))
import reader
from observe import guard,read,save,height,need
ctx.prec=224

from itertools import product,combinations
from flint import fmpz_poly
from infer import wave,free

N=156
EPS=arb("1e-18")
TICK=10**24
GRID=10**44
ZGRID=10**14


@cache
def eigen(k):
    # E4, E6 and Delta. Distinct normalizations by leading q and q^2.
    e,f=[1]+[0]*N,[1]+[0]*N
    for i in range(1,N+1):
        for n in range(i,N+1,i):
            e[n]+=240*i**3
            f[n]-=504*i**5
    E,F=fmpz_poly(e),fmpz_poly(f)
    G=E.pow_trunc(3,N+1)
    diff=G-F.pow_trunc(2,N+1)
    delta=fmpz_poly([int(x)//1728 for x in diff.coeffs()])
    need(delta*1728==diff,"Delta")
    a,b=next((i,j) for j in range(2) for i in range(9) if 4*i+6*j==k-12)
    A=delta*E**a*F**b
    if a<3:
        return [(arb(0),a,b,A,None)]
    B=delta**2*E**(a-3)*F**b
    # T2 coefficient at q^2 gives lambda^2=A4+(lambda-A2)B4+2^(k-1).
    v=int(B[4])
    disc=v*v+4*int(A[4]-A[2]*B[4]+2**(k-1))
    need(disc>0,"spectrum")
    return [((v+sg*arb(disc).sqrt())/2-int(A[2]),a,b,A,B) for sg in (-1,1)]


@cache
def coeff(k,i,n):
    x,_,_,A,B=eigen(k)[i]
    an=arb(A[n])+(x*int(B[n]) if B is not None else 0)
    return an/(arb(n).sqrt()*n**(k//2-1))



def chi(q,n):
    if q==1:
        return 1
    return 0 if n%(2 if q==4 else 3)==0 else (1 if n%q==1 else -1)


def at(p,j):
    return height(p,j) if j<6 else arb("2.6")


@cache
def integral(k,i,q,p,j):
    s=acb(arb(1)/2,at(p,j)) if p else acb(arb("0.37"),arb("1.91"))
    r=arb(k-1)/2
    c=2*arb.pi()/q
    def half(u):
        return sum(chi(q,n)*coeff(k,i,n)*acb(n)**(-u)*acb(c*n).gamma_upper(r+u)
                   for n in range(1,N+1) if chi(q,n))
    g=(s+r).gamma()
    mul=(-1)**(k//2)*chi(q,-1)*acb(c)**(2*s-1)
    x=c*(N+1)
    ratio=(arb(N+2)/(N+1))**(k//2+1)*(-c).exp()
    need(x>k and ratio<1,"tail")
    rem=2*(N+1)*x**(k//2)*(-x).exp()*(1+abs(mul))/(abs(g)*(1-ratio))
    e=arb(0,rem.upper())
    a=half(s)
    return (a+mul*(a.conjugate() if p else half(1-s)))/g+acb(e,e)


@cache
def spatial(k,i,q,d,h):
    z=acb(arb("0.19"),1)*h/arb(d).sqrt()
    if q==1:
        return z.imag**(k//2)*wave(k,i,z)
    # Primitive real character translates recover the twist.
    val=norm=acb(0)
    for u in range(1,q):
        if chi(q,u):
            phase=acb(0,2*arb.pi()*u/q).exp()
            val+=chi(q,u)*wave(k,i,z+arb(u)/q)
            norm+=chi(q,u)*phase
    return z.imag**(k//2)*val/norm


@cache
def form(model,p,j):
    k,d,i,q,sign=model
    m=d//(q*q)
    if not p and j:
        def value(h):
            return spatial(k,i,q,d,h)
    else:
        w=integral(k,i,q,p,j)
        if p:
            phase=acb(0,-at(p,j))
            u=chi(q,p)*acb(p)**(phase-arb(1)/2)
            w*=1-coeff(k,i,p)*u+u*u
        else:
            phase=acb(arb("0.13"),arb("-1.91"))
        def value(h):
            return acb(0) if p and h%p==0 else w*acb(h)**phase
    def pair(h):
        return value(h)+(sign*value(m//h) if h*h!=m else 0)
    return pair(1),[pair(h) for h in free(m,sign)]


def packet(raw):
    return acb(*raw)/TICK


def outer(z):
    e=arb(0,EPS.upper())
    return z+acb(e,e)


def apply(row,x):
    c,a=row
    return c+sum(v*y for v,y in zip(a,x,strict=True))


def rx(model,p,j):
    # Rotate the effect of the masked base to 1 (or i in the odd case).
    k,d,i,q,sign=model
    t=at(p,j)
    w=integral(k,i,q,p,j)
    z=chi(q,p)*acb(p)**acb(arb("-0.5"),-t)
    w*=1-coeff(k,i,p)*z+z*z
    w*=acb(0,-t*(arb(d//(q*q)).log()/2)).exp()
    if sign<0:
        w*=acb(0,1)
    return w


def enclose(row,B,rhs):
    c,a=row
    if not a:
        return c
    if B is None:
        return None
    L=arb_mat([[z.real for z in a],[z.imag for z in a]])*B*rhs
    return c+acb(L[0,0],L[1,0])


def serialize(z):
    def box(x):
        return [int((x*ZGRID).lower().floor().unique_fmpz()),int((x*ZGRID).upper().ceil().unique_fmpz())]
    return [box(z.real),box(z.imag)]


def inspect(model,tape):
    k,d,i,q,sign=model
    m=d//(q*q)
    hs=free(m,sign)
    n=len(hs)
    data={}
    for p,j,raw in tape:
        if d%p==0:
            continue
        y=packet(raw)
        w=rx(model,p,j)
        if not abs(w)>0:
            continue
        val=outer(y)/w
        if not val.imag.contains(0):
            return None
        key=(p if j in (1,2) else 0,j)
        if key in data:
            if not val.real.overlaps(data[key][1]):
                return None
            continue
        c,cols=form(model,p,j)
        data[key]=([ (a/w).real for a in cols],val.real,(val-c/w).real,(y/w-c/w).real)
    rows=list(data.values())
    rank=min(n,len(rows))
    candidates=[]
    B=rhs=None
    if n==0:
        candidates.append([])
    elif rank:
        A=arb_mat([a[:rank] for a,_,_,_ in rows])
        T=A.mid().transpose()
        if not (T*A).det().contains(0):
            matrix=(T*A).solve(T)
            center=matrix*arb_mat([[y] for _,_,_,y in rows])
            x=list(center.entries())+[arb(0)]*(n-rank)
            candidates.append(x)
            if n==rank:
                B=matrix
                rhs=arb_mat([[y] for _,_,y,_ in rows])
            else:
                v=matrix*arb_mat([[-a[rank]] for a,_,_,_ in rows])
                delta=list(v.entries())+[arb(1)]+[arb(0)]*(n-rank-1)
                candidates.append([a+b for a,b in zip(x,delta)])
    for p,j,raw in tape:
        z=enclose(form(model,p,j),B,rhs)
        if z is not None and abs(z-packet(raw))>EPS:
            return None
    images=[enclose(form(model,0,j),B,rhs) for j in (0,1)]
    proofs=[]
    for candidate in candidates:
        ticks=[int((y.mid()*GRID).floor().unique_fmpz()) for y in candidate]
        xs=[arb(t)/GRID for t in ticks]
        if all(abs(apply(form(model,p,j),xs)-packet(raw))<EPS for p,j,raw in tape):
            proofs.append((model,ticks,xs))
    return images,proofs


def prediction(data):
    law,tape,rnd=data
    if law is None:
        return dict(reason="clock")
    k,d=law
    remaining={}
    proofs=[]
    for q,i,sign in product((1,3,4),range(len(eigen(k))),(-1,1)):
        if d%(q*q) or (d==q*q and sign==-1):
            continue
        model=(k,d,i,q,sign)
        outcome=inspect(model,tape)
        if outcome is not None:
            remaining[model]=outcome[0]
            proofs.extend(outcome[1])
    record=dict(models=list(remaining))
    if not remaining:
        return dict(**record,reason="inconsistent")
    if all(z is not None for row in remaining.values() for z in row):
        result=[]
        for vals in zip(*remaining.values()):
            re,im=vals[0].real,vals[0].imag
            for z in vals[1:]:
                re,im=re.union(z.real),im.union(z.imag)
            result.append(serialize(acb(re,im)))
        if all(sum((hi-lo)**2 for lo,hi in z)<(ZGRID//10**7)**2 for z in result):
            return dict(**record,answer=result)
    if rnd==4:
        return dict(**record,reason="budget")
    used={p for p,_,_ in tape}
    first=next(p for p,j,raw in tape if d%p)
    options=[(p,0) for p in reader.MASKS if p not in used and d%p]
    options+=[(first,j) for j in range(3,7) if all((first,j)!=(p,h) for p,h,_ in tape)]
    def gap(a,b,p,j):
        return abs(apply(form(a[0],p,j),a[2])-apply(form(b[0],p,j),b[2]))
    for a,b in combinations(proofs,2):
        if not any(gap(a,b,0,j)>arb("2e-7") for j in (0,1)):
            continue
        for p,j in options:
            if gap(a,b,p,j)>2*EPS:
                return dict(**record,ask=[p,j],witness=[a[:2],b[:2]])
    return dict(**record,reason="no certified separating pair")


if __name__=="__main__":
    guard([],"unused")
    print(json.dumps([prediction(row) for row in json.load(sys.stdin)]))
