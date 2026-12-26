"""Grade with a different lattice basis, direct lines, full shells and another integral split.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from gas import *


def spatial(f):
    a,b,c=f
    # (X,Y)=(x+y,x+2y). Cover the whole reduced box, then cut by exact norm.
    u,v,w=a+b+c,2*a+3*b+4*c,a+2*b+4*c
    limit=isqrt(2*N//a)
    counts=Counter()
    for x in range(-3*limit,3*limit+1):
        for y in range(-2*limit,2*limit+1):
            if x<0 or (x==0 and y<=0):
                continue
            n=x*(u*x+v*y)+w*y*y
            if n<=N:
                counts[n]+=1
    return counts


def canonical(A,B,H):
    while True:
        x,y,z=A,B,H
        if x>z:
            A,B,H=z,-y,x
        elif abs(y)>x:
            k=(abs(y)+x)//(2*x)*(1 if y>0 else -1)
            A,B,H=x,y-2*k*x,z-k*y+k*k*x
        else:
            return (x,abs(y),z)


def neighbor(f,p,idx):
    a,b,c=f
    # Enumerate vectors (1,y) and (0,1). The source used (x,1).
    out=[]
    for y in range(p):
        t=a+b*y+c*y*y
        if not t%p:
            out.append(idx[canonical(t//p,b+2*c*y,p*c)])
    if not c%p:
        out.append(idx[canonical(p*a,b,c//p)])
    return sorted(out)


def physical(r,law,q,key,silent):
    d,forms,order=key
    need(d==r["d"],"scale")
    idx={tuple(f):j for j,f in enumerate(forms)}
    principal=next(i for i,f in enumerate(forms) if f[0]==1)
    need(law["root"]==principal,"origin")
    origin=forms[principal]
    a,b,c=origin
    def deg(p):
        return int(c%p==0)+sum((a+b*y+c*y*y)%p==0 for y in range(p))
    need([deg(p) for p in NEW]==r["nextdegree"],"new splitting")
    # The same exact shell arrays check the first address of each isolated prime.
    counts=[spatial(f) for f in forms]
    for p,j,k in zip(P,r["rootlinks"],r["degree"],strict=True):
        support=[(i,H[p]) for i,H in enumerate(counts) if H[p]]
        expected=[] if k==0 else [(j,k if j==principal else 1)]
        need(support==expected,"prime address")
    grid=Counter()
    for p,A in zip(TEST,r["unseen"],strict=True):
        for i,f in enumerate(forms):
            actual=neighbor(f,p,idx)
            need(actual==A[i],"unseen")
            if i==r["port"]:
                continue
            grid["held"]+=1
            grid["copy"]+=int(actual==A[r["port"]])
            if len(actual)==2:
                grid["split"]+=1
                grid["copy_split"]+=int(actual==A[r["port"]])
                if tuple(f) in silent:
                    grid["silent_split"]+=1
    for f in forms:
        if tuple(f) in silent:
            j=idx[tuple(f)]
            need(all(not counts[j][p] for p in P),"silent")
            grid["silent"]+=1
    return counts,dict(grid)


def integrate(d,counts):
    # Reflected s, split at 9/8. Keep spatial components separate until the final sum.
    z=1-S
    alpha=2*PI/R(d).sqrt()
    T=R(9)/8
    k=alpha/T
    tail=2*(-k*(N+1)).exp()/(alpha*(1-(-k).exp()))
    need(tail<R("1e-12"),"second tail")
    terms={}
    for n in set().union(*(set(r) for r in counts)):
        x=n*alpha
        terms[n]=(C(x*T).gamma_upper(z)*x**(-z)
                  +C(x/T).gamma_upper(1-z)*x**(z-1))
    v=[sum(count*terms[n] for n,count in row.items()) for row in counts]
    pole=(T**(z-1)/(z-1)-T**z/z)/2
    return v,pole,error(tail),alpha**S/S.gamma()


def score(key,r,law,gas,silent):
    d,forms,b=key
    rows,grid=physical(r,law,gas,key,silent)
    partial,pole,uncertainty,factor=integrate(d,rows)
    h=law["total"]
    cs=cosines(h)
    # Half-angle identity is independent of the cosine call used in the forecast.
    alt=[1-2*(PI*j/h).sin()**2 for j in range(h//2+1)]
    worst=crit=0.
    wrong=inert=0
    merge=None
    for l,(phase,(pin,guess)) in enumerate(zip(law["phase"],gas,strict=True)):
        expected=coeff(phase,r,cs)
        need(digest(expected)==pin,"seal")
        actual=[R(0)]*(N+1)
        completed=C(0)
        for j,t in enumerate(phase):
            v=alt[t]*(1 if j==law["root"] else 2)
            completed+=v*(partial[j]+pole)
            for n,u in rows[j].items():
                actual[n]+=v*u
        check=(completed+uncertainty)*factor
        value=C(*map(R,guess))
        need(check.overlaps(value) and abs(value-check)<R("1e-8"),"critical")
        crit=max(crit,float(abs(value-check).upper()))
        for u,v in zip(expected[1:],actual[1:],strict=True):
            if not (v.is_zero() and u.is_zero()):
                need(v.overlaps(u),"spatial coefficient")
                worst=max(worst,float(abs(u-v).upper()))
        if not l:
            prior=actual
        if l==1:
            for p in P:
                if p*p>N:
                    break
                delta=r["degree"][P.index(p)]-1
                mix=(prior[p]+actual[p])/2
                discrepancy=(prior[p*p]+actual[p*p])/2-mix*mix+delta
                if abs(discrepancy)>R("1e-9"):
                    merge=p
                    break
        for p,k in zip(P,r["degree"]):
            if p*p>N:
                break
            if not k:
                inert+=1
                wrong+=int(not (actual[p]*actual[p]-1).overlaps(actual[p*p]))
    need(worst<1e-9,"resolution")
    need(merge is not None and inert>0 and wrong==inert,"controls")
    return dict(d=d,n=len(forms),grid=grid,first_mixture_failure=merge,wrong_inert=wrong,
                coefficient_error=worst,critical_error=crit,
                silent=[i for i,f in enumerate(forms) if tuple(f) in silent])


if __name__=="__main__":
    need(Path("forecast.sha256").exists(),"unsealed")
    old=load("../local_global/secret")
    silent={tuple(f) for f,v in zip(old,load("../local_global/sealed"),strict=True) if not any(v["prime"])}
    need(len(silent)==4,"silent roster")
    summary=[]
    for data in zip(load("secret"),load("extension"),load("basis"),load("gas"),strict=True):
        out=score(*data,silent)
        print(out["d"],out["grid"],out["critical_error"],flush=True)
        summary.append(out)
    need(sum(len(o["silent"]) for o in summary)==4,"coverage")
    save("checked",summary)
