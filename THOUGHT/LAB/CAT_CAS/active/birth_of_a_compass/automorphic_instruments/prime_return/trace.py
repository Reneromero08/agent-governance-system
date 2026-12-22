"""Independent reconstruction by principal lattice moments over Q.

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
from flint import fmpq as F,fmpq_mat as Q
from itertools import combinations

ctx.prec=540
def audit(d,h,P=2,U=3,N=768,joint=False):
    @lru_cache(None)
    def moment(n):
        t=0
        # All principal ideals modulo sign with norm n, not the norm-two lattice.
        for y in range(isqrt(4*n//d)+1):
            r=4*n-d*y*y
            z=isqrt(r)
            if z*z!=r or (z-y)%2:
                continue
            for x in set([z,-z]):
                if not y and x<=0:
                    continue
                t+=sum(comb(2*h,2*j)*x**(2*h-2*j)*(-d*y*y)**j for j in range(h+1))
        return F(t,(4*n)**h)
    @lru_cache(None)
    def epsilon(p):
        if p==2:
            return 1 if d%8==7 else -1
        return 1 if any((x*x+d)%p==0 for x in range(p)) else -1
    @lru_cache(None)
    def mixed(a,b):
        # Only the P,U-smooth first index enters this recurrence.
        g=gcd(a,b)
        x=1
        total=F(0)
        while g%x==0:
            y=1
            sign=1
            while g%(x*y)==0:
                total+=sign*moment(a*b//(x*y)**2)
                y*=U
                sign*=epsilon(U)
            x*=P
        return total
    def gram(S):
        return Q([[mixed(i,j) for j in S] for i in S])
    S=[1]
    for j in range(1,12):
        trial=S+[P**j]
        if gram(trial).rank()==len(S):
            break
        S=trial
    else:
        raise ValueError("rank guard")
    first=S.copy()
    for j in range(1,4):
        start=len(S)
        for a in first:
            trial=S+[U**j*a]
            if gram(trial).rank()>len(S):
                S=trial
        if len(S)==start:
            break
    else:
        raise ValueError("block guard")
    G=gram(S)
    r=len(S)
    def action(p):
        return Q([[mixed(i,p*j)+(epsilon(p)*mixed(i,j//p) if j%p==0 else 0)
                   for j in S] for i in S])
    Gi=G.inv()
    def T(p):
        return Gi*action(p)
    def column(n):
        return Q([[mixed(i,n)] for i in S])
    chosen=None
    for p in ([P,U,0] if joint else [P,U]):
        B=T(p) if p else T(P)+T(U)
        v=Gi*column(1)
        basis=[]
        for _ in S:
            basis.append([a[0] for a in v.tolist()])
            v=B*v
        K=Q(basis).transpose()
        if K.rank()==r:
            chosen=p
            break
    need(chosen!=None,"cyclic prime missing")
    poly=B.charpoly()
    vals=[]
    for root,order in poly.complex_roots():
        need(order==1 and root.imag.contains(0),"multiplicity")
        x=root.real
        # Certify real roots independently by signs at rational endpoints.
        grid=10**110
        mid=int((x.mid()*grid).floor().unique_fmpz())
        l,u=F(mid-1,grid),F(mid+2,grid)
        need(poly(l)*poly(u)<0,"root interval")
        vals.append(R(F(mid,grid),F(2,grid)))
    need(len(vals)==r and all(not a.overlaps(b) for a,b in combinations(vals,2)),"separation")
    V=Mat([[R(1) if i==0 else z**i for i in range(r)] for z in vals])
    coeff=Q([[mixed(i,n) for n in range(1,N+1)] for i in S])
    coords=K.inv()*Gi*coeff
    waves=V*Mat(coords)
    I=Q([[int(i==j) for j in range(r)] for i in range(r)])
    def polynomial(a):
        w=Q(r,r)
        for z in reversed(a):
            w=B*w+z*I
        return w
    matched=[]
    for p in range(2,98):
        if not prime(p):
            continue
        operator=polynomial([coords[i,p-1] for i in range(r)])
        need(G*operator==action(p),"full prime matrix")
        matched.append(p)
    def multiplicity(p):
        t=T(p).charpoly()
        return [[f.degree(),i] for f,i in t.factor()[1]]
    print(d,"rank",len(first),r,"prime",chosen,"operators",len(matched),flush=True)
    return dict(S=S,rank2=len(first),prime=chosen,gram=str(G.det()),factors2=multiplicity(P),
        factors3=multiplicity(U),polynomial=str(poly),operators=matched,
        waves=[[pack(x) for x in row] for row in waves.tolist()])
if __name__=="__main__":
    guard(["secret"],"trace")
    save("trace",[audit(*key) for key in load("secret")])
