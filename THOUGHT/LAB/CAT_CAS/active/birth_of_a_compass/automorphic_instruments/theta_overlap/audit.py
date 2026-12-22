"""Check every lower minor, underlying coefficient relation and unobserved complex point.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
"""
from data import *
from math import gcd,isqrt
from fractions import Fraction
from ask import answer
from learn import decide

def system(r,ids):
    for d in [5,7,11]:
        if r==d:
            return d,0
        if r==25*d:
            return d,1
        if r==9*d:
            return d,2 if 4*d in ids else 3
    raise ValueError("panel")

def sine(r,ids):
    return arb_mat([[2*(2*pi*i*j/r).sin()/arb(r).sqrt() for j in range(1,r//2+1)] for i in ids])

def extract(h,n,M):
    # Read a full linear coefficient row of the lower level and lift it back.
    def odd(x,i):
        if n==1:
            return x[i-1]
        if i%n:
            return arb(0)
        j=(i//n)%h
        if not j:
            return arb(0)
        return x[j-1] if 2*j<h else -x[h-j-1]
    D=[]
    for a in M.tolist():
        t=[a[n*i-1] for i in range(1,h//2+1)]
        need(all(control(x,odd(t,i)) for i,x in enumerate(a,1)),"lift")
        D.append([n*x for x in t])
    return arb_mat(D)

def control(x,y):
    return abs(x-y)<tol

def entry(M,i,j):
    return acb(M[i,2*j],M[i,2*j+1])

def verdict(x,y):
    t=abs(x-y)
    need(t<tol or t>tol,"control boundary")
    return int(t<tol)

def verify(k,i,j,result,observed,fresh):
    q,ids=k["A"][i]
    r,other=k["B"][j]
    d=q//9
    e,group=system(r,other)
    dim=0 if e!=d else [(d-3)//2,(d-3)//2,1,0][group]
    m,n=len(ids),len(other)
    need(dim==len(result["free"]) and result["widths"]==[m,n],"dimension")
    M=stack(openmat(observed["A"][i]),openmat(observed["B"][j]))
    square=restrict(M,result["rows"],result["cols"])
    det=abs(square.det())
    need(square.nrows()==m+n-dim and det>0,"minor")
    out=dict(q=q,r=r,system=e,mask=group,dim=dim,extraA=m-dim,extraB=n-dim,
             logdet=int((det.log()/arb(10).log()).lower().floor().unique_fmpz()))
    if not dim:
        return out
    L=unpackmat(result["left"])
    R=unpackmat(result["right"])
    h=gcd(q,r)
    a,b=isqrt(q//h),isqrt(r//h)
    need(a*a*h==q and b*b*h==r,"square class")
    P=arb_mat([[int(u==v) for v in range(1,q//2+1)] for u in ids])
    x=extract(h,a,L*P)
    y=extract(h,b,R*sine(r,other))
    need(maximum(x-y)<tol,"coefficient identity")
    X=L*L.transpose()
    Y=R*R.transpose()
    need(abs(X.det())>0 and maximum(a*X-b*Y)<tol,"Gram identity")
    need(all(abs(X[t,t]-1)<tol for t in range(dim)),"normalization")
    ratio=arb(result["ratio"])
    need(abs(ratio-arb(r)/q)<tol,"scale")
    x=L*openmat(fresh["A"][i])
    right=openmat(fresh["B"][j])
    y=R*right
    wrong=R*openmat(fresh["same"][j])
    shift=R*take(right,list(range(1,n))+[0])
    tests=[(entry(x,t,s),t,s) for t in range(dim) for s in range(3)]
    hits=lambda z:sum(verdict(w,entry(z,t,s)) for w,t,s in tests)
    out.update(ratio=str(Fraction(r,q)),equal=bool(abs(ratio-1)<tol),total=len(tests),
               hits=hits(y),same=hits(wrong),cyclic=hits(shift) if n>1 else None,
               max_error=float(max(abs(w-entry(y,t,s)).upper() for w,t,s in tests)))
    return out

def probe():
    questions=get("questions")
    pairs=get("hidden")
    responses=get("responses")
    calls=get("calls")
    k=get("key")
    out=[]
    for (q,_),bit,rows,w,resp,call in zip(k["A"],k["coin"],pairs,questions,responses,calls,strict=True):
        s=[answer(x,w) for x in rows]
        need(resp==s[0] and call==decide(s[0]),"reply")
        out.append(dict(q=q,draw=bit,called=call,hit=call==bool(bit),both=[decide(t) for t in s[::1-2*bit]],
                        fixed=[bool(abs(arb(t[0],2)/den)<arb("1e-34")) for t in rows[::1-2*bit]],
                        absolute=[float(abs(arb(t)).upper()) for t in s[::1-2*bit]]))
    return out

def crossing(k,fresh):
    # Independent reference for A via signed Hurwitz differences at s, not 1-s.
    ctx.prec=496
    errors=[]
    for (q,r),pkt in zip(k["A"],fresh["A"],strict=True):
        A=openmat(pkt)
        for j,s in enumerate(points(True)):
            u=(s+1)/2
            factor=acb(q/pi)**u*u.gamma()*acb(q)**(-s)
            for i,t in enumerate(r):
                z=factor*(s.zeta(arb(t)/q)-s.zeta(1-arb(t)/q))
                need(z.overlaps(entry(A,i,j)),"spatial reference")
                errors.append(float(abs(z-entry(A,i,j)).upper()))
    return dict(checked=len(errors),largest=max(errors))

def audit():
    key=get("key")
    fresh=get("fresh")
    data=get("training")
    rel=get("relations")
    need(len(rel)==3 and all(len(row)==12 for row in rel),"complete")
    rows=[verify(key,i,j,z,data,fresh) for i,r in enumerate(rel) for j,z in enumerate(r)]
    keep=[z for z in rows if z["dim"]]
    stats={k:sum(z[k] for z in keep) for k in ["dim","total","hits","same","equal"]}
    stats["shifted"]=[sum(z["cyclic"] for z in keep if z["cyclic"] is not None),
                      sum(z["total"] for z in keep if z["cyclic"] is not None)]
    stats["worst"]=max(z["max_error"] for z in keep)
    print(stats,flush=True)
    p=probe()
    print(p,flush=True)
    return dict(pairs=rows,stats=stats,probe=p,reference=crossing(key,fresh))

if __name__=="__main__":
    record("audit",audit())
