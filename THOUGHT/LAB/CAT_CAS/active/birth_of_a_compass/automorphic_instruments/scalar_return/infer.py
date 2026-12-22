"""From one scalar prefix to a trace metric, algebra and reflected signs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
from math import gcd
cols=list(range(1,23))
def gram(a,e):
    @lru_cache(None)
    def g(i,j):
        return sum((t**e if e>=0 else 1)*a[i*j//(t*t)]
                   for t in range(1,(gcd(i,j) if e>=0 else 1)+1) if i%t==0 and j%t==0)
    return g
def psd(g):
    H=[[g(i,j) for j in cols] for i in cols]
    piv=[]
    for k,n in enumerate(cols):
        q=H[k][k]
        if q<0 or (not q and any(H[k][k+1:])):
            return None
        if q:
            piv.append(n)
            for j in range(k+1,len(cols)):
                for i in range(j,len(cols)):
                    H[j][i]-=H[k][i]*H[k][j]/q
    return piv
def get_basis(a):
    ranks=[]
    answers=[]
    for e in range(-1,9):
        b=psd(gram(a,e))
        ranks.append(len(b) if b else None)
        if b and len(b)<=16:
            answers.append((len(b),e,b))
    answers.sort()
    need(answers and (len(answers)==1 or answers[0][0]<answers[1][0]),"rank")
    return *answers[0],ranks
def poly_eval(P,X):
    I=eye(X.nrows())
    y=0*I
    for t in reversed(list(P)):
        y=y*X+t*I
    return y
def projectors(X):
    poly=X.charpoly()
    factors=poly.factor()[1]
    if any(n!=1 for _,n in factors):
        return None
    H=[]
    for f,_ in factors:
        q=poly//f
        u,v,_=q.xgcd(f)
        need(u==fmpq_poly([1]),"coprime")
        H.append(poly_eval(q*v,X))
    I=eye(X.nrows())
    need(sum(H,0*I)==I and all(t*t==t for t in H) and
         all(t*u==0*I for t,u in combinations(H,2)),"idempotents")
    return H
def signs(H):
    return [sum((k*t for k,t in zip(w,H)),0*H[0]) for w in product([-1,1],repeat=len(H))]
def algebra(a,g,B,e):
    d=len(B)
    R=Mat([[g(i,j) for j in B] for i in B]).inv()
    def col(j):
        return R*Mat([[g(i,j)] for i in B])
    def action(p):
        return R*Mat([[g(i*p,j)+(p**e*g(i//p,j) if i%p==0 else 0)
                       for i in B] for j in B])
    need(2*max(B)**2<=512 and e==1,"calibrated law")
    A=action(2)
    C=action(3) if 3*max(B)**2<=512 else 0*A
    need(A*C==C*A,"commutation")
    for k in range(81):
        X=A+k*C
        H=projectors(X)
        if H is not None:
            break
    else:
        raise ValueError("no generator")
    basis=[eye(d)]
    for _ in range(d-1):
        basis.append(X*basis[-1])
    T=Mat([[p[i,0] for p in basis] for i in range(d)]).inv()
    def op(j):
        return sum((coef*power for coef,power in zip((T*col(j)).entries(),basis)),0*X)
    L={i:op(i) for i in cols+primes if i*max(B)<=512}
    need(L[1]==eye(d) and L[2]==A and (not k or L[3]==C),"regular action")
    need(all(dot(L[i],L[j])==g(i,j) for i in cols for j in cols),"metric")
    return L,H,k

def high(t,N,v):
    x=(-2*pi*t/N).exp()
    return arb(t*t)/N*(sum(arb(u)*x**j for j,u in enumerate(v,1))+err(tail(x,len(v)+1)))
def infer(row):
    a=[Q(0)]+list(map(Q,row))
    d,e,B,ranks=get_basis(a)
    g=gram(a,e)
    L,H,k=algebra(a,g,B,e)
    signed=[(S,[dot(S,L[i]) for i in cols]) for S in signs(H)]
    x=(-2*pi/40).exp()
    observed=sum(arb(a[i])*x**i for i in range(1,513))+err(tail(x,513))
    compatible=[(N,S,z) for N in range(100,161) for S,z in signed
                if high(40,N,z).overlaps(observed)]
    result=dict(d=d,e=e,basis=B,ranks=ranks,generator=k,
                gram=[[str(g(i,j)) for j in cols] for i in cols],
                projections=[int(trace(p)) for p in H],
                scalar=[n for n,_,z in compatible if abs(z[0])==1],
                levels=[n for n,_,_ in compatible],
                products=[[p,q,str(dot(L[p],L[q])-(p**e if p==q else 0))]
                          for p in primes for q in primes if p<=q and p in L and q in L])
    if len(compatible)==1:
        N,E,V=compatible[0]
        options=[]
        for S,v in signed:
            for r in sizes:
                options.append(dict(r=r,signed=list(map(str,v)),
                    plus=int((d+trace(E*S))/2)))
        result.update(N=N,root=list(map(str,V)),plus=int((d+trace(E))/2),
                      options=sorted(options,key=lambda u:(u["r"],u["signed"])))
    return result
if __name__=="__main__":
    guard(["prefix"],"model")
    out=[]
    for row in load("prefix"):
        t=infer(row)
        out.append(t)
        print(t["d"],t["e"],t["basis"],t["ranks"],t["generator"],t["levels"],len(t.get("options",[])),len(t["products"]))
    save("model",out)
