"""One real gas sample and two critical directions. No upper parameter bounds.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
guard(["minimal"],"triples")
panel=load("minimal")
S,T=panel["real_scale"],panel["unit_scale"]
def direction(z):
    return box(C(*z)/T,R(1)/T)
@lru_cache(None)
def bend(j):
    x=1/R(4*j+2)
    return 2*x.atan()-(2*x).atan()
def index(y,z):
    value=(direction(y)**2/direction(z)).arg()/2
    if not value>0:
        return None
    out=[]
    for b in range(1,4097):
        if value>R(1)/(64*b*b):
            return [out,b-1]
        acc=R(0)
        for a in range(b+1,b+4097):
            acc+=bend(a-1)
            if acc.overlaps(value):
                out.append((a,b))
            if acc>value or acc+R(1)/(64*a*a)<value:
                break
        else:
            return None
    return None
@lru_cache(None)
def points(p,N):
    # O = Z + Z w for w+wbar=1, w*wbar=p. Use representatives modulo sign.
    out=[]
    for k in range(isqrt(4*N//(4*p-1))+1):
        for j in range(-2*isqrt(N)-2,2*isqrt(N)+3):
            n=j*j+j*k+p*k*k
            if 0<n<=N and (k or j>0):
                out.append((n,(2*j+k)**2-2*n))
    return out
@lru_cache(None)
def wave(p,r,N):
    w=R(0)
    for n,u in points(p,N):
        x=R(u)/n
        a,b=R(2),x
        for j in range(r):
            a,b=b,x*b-a
        w+=a/(2*n**12)
    return widen(w,R(1)/(10*N**10))
def solve(row):
    x,y,z=row
    measured=widen(R(x)/S,R(1)/S)
    cand=index(y,z)
    if cand is None or measured.contains(0):
        return dict(abstain=True)
    p=2
    while not abs(measured)>R(3)/(10*(p-1)**10):
        p+=1
        if p>4096:
            return dict(abstain=True)
    alive=[(u,a,b) for u in range(2,p) for a,b in cand[0]]
    sizes=[len(alive)]
    for n in (32,128,2048):
        alive=[(u,a,b) for u,a,b in alive if
               (wave(u,a,n).log()-wave(u,b,n).log()).overlaps(measured)]
        sizes.append(len(alive))
    return dict(last_b=cand[1],last_D=4*(p-1)-1,indices=[list(t) for t in cand[0]],sizes=sizes,
                survivors=[[4*u-1,a,b] for u,a,b in alive])
out=[solve(r) for r in panel["rows"]]
print("abstentions",sum(r.get("abstain",False) for r in out))
print("remaining", [len(r.get("survivors",[])) for r in out])
save("triples",out)
