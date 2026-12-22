"""Minimum prefix costs and rational ambiguity witnesses after calibration.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import *
from flint import fmpq_poly as Poly


def prefix(b,y):
    N=b["level"]
    m=b["mom"]
    d=m[0]
    G=Mat([m[k:k+d] for k in range(d)])
    inv=G.inv()
    f=Poly((-inv*Mat(d,1,m[d:])).entries()+[1])
    def vec(p):
        return Mat(d,1,(p%f).coeffs()+[0]*(d-len((p%f).coeffs())))
    def poly(x):
        return Poly((inv*Mat(d,1,x)).entries())
    @lru_cache(None)
    def T(n):
        if n==1:
            return Poly([1])
        p=gcdprime(n)
        if p==n:
            return poly(b["columns"][str(p)])
        r=T(p)*T(n//p)
        if not n%(p*p):
            r-=p*T(n//(p*p))
        return r%f
    target=Mat(d,1,y["t2"])
    A=[]
    indices=[]
    first=None
    for n in range(1,N-3,2):
        u=(G*vec(T(n))).entries()
        if Mat(A+[u]).rank()==len(A):
            continue
        A.append(u)
        indices.append(n)
        if first is None and Mat(A+[target.entries()]).rank()==len(A):
            first=n
        if len(A)==d:
            break
    need(first and len(A)==d,"genus")
    coeff=Mat(A).transpose().inv()*target
    need(first==max(n for n,c in zip(indices,coeff.entries()) if c),"last essential coordinate")
    # Earlier rows evaluate to 0 on this trace mixture and the target to 1.
    j=indices.index(first)
    witness=Mat(A).inv()*Mat(d,1,[int(k==j)/coeff[j,0] for k in range(d)])
    need((target.transpose()*witness)[0,0]==1,"witness")
    need(all(((G*vec(T(n))).transpose()*witness)[0,0]==0 for n in range(1,first,2)),"prefix")
    # Work in Q[X]/(f), testing equality under each embedding.
    def op(z):
        return Mat([vec(z*Poly([0]*j+[1])).entries() for j in range(d)]).transpose()
    U=op(poly(y["t2"]))
    V=op(T(3))
    ties=[]
    for g,r in V.charpoly().factor()[1]:
        if r==1:
            continue
        need(g.degree()==1,"need algebraic pair proof")
        a=-g[0]/g[1]
        E=V-a*eye(d)
        def restricted(M):
            # Rational left kernel of E.
            R,k=Mat([x+z for x,z in zip(E.tolist(),eye(d).tolist())]).rref()
            B=Mat([row[d:] for row in R.tolist() if not any(row[:d])])
            need(B.nrows()==r and B*E==Mat(r,d),"kernel")
            H=B*M*B.transpose()*(B*B.transpose()).inv()
            need(H*B==B*M,"restriction")
            return H.charpoly()
        def simple(h):
            return h.gcd(h.derivative()).degree()==0
        h=restricted(U)
        need(simple(h),"no target separation")
        def split(p):
            return restricted(op(T(p)))
        p=next(p for p in range(5,N,2) if gcdprime(p)==p and simple(split(p)))
        sign=restricted(op(poly(y["signs"])))
        ties.append(dict(at3=int(a),size=r,T2=str(h),choice=p,response=str(split(p)),sign=str(sign)))
    return dict(N=N,d=d,indices=indices,first=first,coeff=list(map(str,coeff.entries())),
                trace_mixture=list(map(str,witness.entries())),ties=ties)


if __name__=="__main__":
    guard(["signals","forecast"],"prefix")
    out=[prefix(b,y) for b,y in zip(load("signals"),load("forecast"),strict=True)]
    for t in out:
        print(t["N"],t["d"],t["first"],t["indices"][-1],t["ties"])
    save("prefix",out)
