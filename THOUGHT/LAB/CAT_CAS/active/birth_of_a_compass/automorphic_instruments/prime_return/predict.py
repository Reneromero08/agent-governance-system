"""Generate ideal extensions from inferred arithmetic. No lattice-shell targets.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
P=2
N=640
def classes(d):
    return [[a,b,(b*b+d)//(4*a)] for a in range(1,isqrt(d//3)+1) for b in range(-a,a+1)
            if (b*b+d)%(4*a)==0 and b*b+d>=4*a*a
            and (b>=0 or (b!=-a and b*b+d!=4*a*a))]
@lru_cache(None)
def root(d,p):
    return next((v for v in range(p) if (v*v-v+(d+1)//4)%p==0),None)
@lru_cache(None)
def generator(d,ideal):
    n=1
    for p,t in ideal:
        n*=p**t
    for y in range(isqrt(4*n//d)+1):
        v=4*n-d*y*y
        r=isqrt(v)
        if r*r!=v or (r-y)%2:
            continue
        for x in (r,-r):
            a=(x-y)//2
            if gcd(a,y)==1 and all((a+y*root(d,p))%p==0 for p,t in ideal):
                return (x,y)
    return None
def find(d,H,p,m,aux=1,e=1):
    for b in range(e):
        for a in range(H):
            ideal=tuple((w,u) for w,u in ((p,m),(P,a),(aux,b)) if u)
            g=generator(d,ideal)
            if g:
                return a,b,g
    return None
def unit(d,h,g):
    z=C(g[0],g[1]*R(d).sqrt())
    return (z/z.conjugate())**h
def roots(z,n):
    need(abs(z).contains(1),"unit")
    return [C(0,(z.arg()+2*R.pi()*i)/n).exp() for i in range(n)]
def basis(d,H,e,h):
    g=generator(d,((P,H),))
    need(g and not any(generator(d,((P,i),)) for i in range(1,H)),"order")
    w=unit(d,h,g)
    q=1
    if e!=1:
        need(prime(e),"noncyclic quotient untested")
        q=next(p for p in range(3,98,2) if prime(p) and p not in (d,P) and root(d,p)!=None and not find(d,H,p,1))
        a,_,g2=find(d,H,q,e)
    rows=[]
    for x in roots(w,H):
        for y in ([C(1)] if e==1 else roots(unit(d,h,g2)/x**a,e)):
            rows.append((x,y))
    return q,rows,w
def local(d,h,H,e,q,p,rows):
    if p==d:
        return [R((-1)**h)]*len(rows),0
    if root(d,p) is None:
        return [R(0)]*len(rows),-1
    if p in (P,q):
        return [2*z[0 if p==P else 1].real for z in rows],1
    a,b,g=find(d,H,p,1,q,e)
    c=unit(d,h,g)
    return [2*(c/x**a/y**b).real for x,y in rows],1
def prime_table(d,h,H,e,q,rows):
    coeff=[[R(1)]*(N+1) for _ in rows]
    primes={}
    for p in range(2,N+1):
        if not prime(p):
            continue
        values,det=local(d,h,H,e,q,p,rows)
        if p<=97:
            primes[str(p)]=[pack(x) for x in values]
        for data,v in zip(coeff,values):
            power=p
            a,b=R(1),v
            while power<=N:
                for n in range(power,N+1,power):
                    if (n//power)%p:
                        data[n]*=b
                a,b=b,v*b-det*a
                power*=p
    return coeff,primes
def targets(d,h,coeff):
    scale=2*R.pi()/R(d).sqrt()
    def kernel(x,s):
        lx=x.log()
        return C(x).gamma_upper(s+h)*(-s*lx).exp()+C(x).gamma_upper(1-s+h)*((s-1)*lx).exp()
    grid=[scale*n for n in range(1,N+1)]
    kernels=[[kernel(x,s) for x in grid] for s in times]
    theta=[R(2).sqrt()*(2*x)**h*(-2*x).exp() for x in grid]
    n=N+1
    x=scale*n
    rho=(-scale).exp()*(R(n+1)/n)**(h+1)
    need(rho<1 and x>h+3,"tail")
    B=n*x**h*(-x).exp()/(1-rho)
    out=[]
    for a in coeff:
        f=sum(y*z for y,z in zip(a[1:],theta))
        vals=[]
        for s,w in zip(times,kernels):
            partial=sum(y*z for y,z in zip(a[1:],w))
            vals.append(put(disk(partial,2*B/(x-h-3))*(s*scale.log()).exp()/(s+h).gamma()))
        out.append(dict(half=pack(box(f,B*2**(h+1))),L=vals))
    return out
def predict(info):
    d,h,H=info["D"],info["h"],info["H"]
    forms=classes(d)
    e=len(forms)//H
    need(e*H==len(forms),"index")
    q,rows,w=basis(d,H,e,h)
    need(w.real.overlaps(R(info["num"])/info["den"]),"return")
    data,primes=prime_table(d,h,H,e,q,rows)
    def distinct(v):
        return all(not x.overlaps(y) for x,y in combinations(v,2))
    groups=[list(range(i*e,(i+1)*e)) for i in range(H)]
    need(distinct([R(primes[str(P)][g[0]]) for g in groups]),"visible")
    if e>1:
        need(all(distinct([R(primes[str(q)][i]) for i in g]) for g in groups),"question")
    best=next((int(p) for p,v in primes.items() if distinct(list(map(R,v)))),None)
    print("D",d,"order",H,"index",e,"add",q,"first solo",best,flush=True)
    return dict(D=d,h=h,H=H,e=e,q=q,forms=forms,first_solo=best,groups=groups,
                primes=primes,targets=targets(d,h,data))
from itertools import combinations
if __name__=="__main__":
    guard(["decision10"],"forecast")
    save("forecast",[predict(t) for t in load("decision10")["laws"]])
