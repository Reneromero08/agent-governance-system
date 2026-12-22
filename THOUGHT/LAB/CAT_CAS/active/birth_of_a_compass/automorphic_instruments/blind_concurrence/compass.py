"""Reconstruct a common reciprocal function from quadratic local responses.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from flint import arb,acb,ctx,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,guard,need,signal
ctx.prec=204

P=(2,3,5,7,11,13,17)
times=[arb(t)/100 for t in [40,140,260]]
S=[acb(arb(1)/2,t) for t in times]+[acb(arb(37)/100,arb(191)/100),acb(arb(63)/100,arb(191)/100)]
U={p:[acb(p)**(-s) for s in S] for p in P}
# Lagrange weights for evaluation at zero
W={p:[a*b/((x-a)*(x-b)) for x,a,b in [(u,v,w),(v,w,u),(w,u,v)]]
   for p,(u,v,w) in ((p,U[p][:3]) for p in P)}
triples=list(combinations(P,3))


def bounds(v):
    def pair(x):
        return [int((x*10**14).lower().floor().unique_fmpz()),int((x*10**14).upper().ceil().unique_fmpz())]
    return [pair(x) for x in (v.real,v.imag)]


def hull(values):
    it=iter(values)
    z=next(it)
    for a in it:
        z=acb(z.real.union(a.real),z.imag.union(a.imag))
    return z


def solve(row,fixed=False):
    H={p:[signal(x) for x in line] for p,line in zip(P,row,strict=True)}
    design={p:[x*y for x,y in zip(H[p],W[p],strict=True)] for p in P}
    @cache
    def inverse(t):
        mat=acb_mat([design[p] for p in t])
        if not abs(mat.det())>0:
            return None
        return mat.solve(acb_mat([[1],[1],[1]])).entries()
    possible=[]
    for group in ([P[:3]] if fixed else combinations(P,5)):
        z=next((inverse(t) for t in combinations(group,3) if inverse(t) is not None),None)
        if z is None:
            return "unresolved rank"
        if any(not sum(a*b for a,b in zip(design[p],z)).contains(1) for p in group):
            continue
        if any(not abs(x)>0 for x in z):
            return "unresolved zero"
        local={}
        for p in group:
            x,y=U[p][:2]
            a,b=[(h*w-1)/u for h,w,u in zip(H[p][:2],z[:2],(x,y))]
            B=(a-b)/(x-y)
            local[p]=(a-x*B,B)
        possible.append((group,[1/a for a in z],local))
    return possible or "no common values"


@cache
def G(k,j):
    s=S[j]
    return acb(2*arb.pi())**(-s)*(s+arb(k-1)/2).gamma()


def law(L):
    poss=[]
    for k in range(2,35,2):
        y=[v*G(k,j) for j,v in enumerate(L)]
        if any(not abs(x)>0 for x in y):
            return None
        a,b,c=[v/v.conjugate() for v in y]
        z=a/b
        if z.real>0:
            alpha=z.arg()
        elif z.real<0:
            alpha=(-z).arg()+arb.pi()
        elif not z.imag.contains(0):
            alpha=z.arg()
        else:
            return None
        # log(D) = alpha + 2*pi*j. alpha is in [-pi,2*pi].
        for j in range(-1,4):
            d=(alpha+2*j*arb.pi()).exp()
            if d<1 or d>100000:
                continue
            if d.rad()>arb("0.4"):
                return None
            n=round(float(d.mid()))
            if not (1<=n<=100000 and d.contains(n)):
                continue
            factors=[v*acb(0,t*arb(n).log()).exp() for v,t in zip((a,b,c),times)]
            if all(x.overlaps(y) for x,y in combinations(factors,2)):
                poss.append((k,n,factors[0]))
    return poss[0] if len(poss)==1 else None


def plan(row,fixed=False):
    sets=solve(row,fixed)
    if isinstance(sets,str):
        return dict(ask=[],reason=sets),None
    L=[hull(y[j] for _,y,_ in sets) for j in range(3)]
    rule=law(L)
    valids=[g for g,_,_ in sets]
    local={str(p):[bounds(hull(c[p][j] for g,l,c in sets if p in g)) for j in range(2)]
           for p in P if any(p in g for g in valids)}
    out=dict(groups=valids,local=local,opening=list(map(bounds,L)),ask=[])
    if rule is None:
        return dict(**out,reason="completion"),None
    k,d,eps=rule
    ask=next(a for n in range(1,4) for a in combinations(P,n) if all(set(a)&set(g) for g in valids))
    out.update(ask=ask,law=[k,d],epsilon=bounds(eps))
    return out,(sets,rule)


def predict(row,reply):
    record,state=plan(row)
    if state is None:
        return record
    sets,(k,d,eps)=state
    raw=dict(zip(record["ask"],map(signal,reply),strict=True))
    full=[]
    for group,_,polys in sets:
        options=[]
        for p in raw:
            if p not in group:
                continue
            a,b=polys[p]
            u=U[p][3]
            den=1+u*(a+b*u)
            if abs(den)>0:
                options.append(raw[p]/den)
        if not options:
            return dict(record,reason="zero anchor")
        if all(v.overlaps(w) for v,w in combinations(options,2)):
            full.append(options[0])
    if not full:
        return dict(record,reason="no anchor")
    anchor=hull(full)
    reflected=eps*(G(k,3)*anchor).conjugate()/G(k,4)*acb(d)**((S[3].conjugate()-S[4])/2)
    return dict(record,anchor=bounds(anchor),answer=bounds(reflected))


if __name__=="__main__":
    replay="--check" in sys.argv
    if sys.argv[1]=="ask":
        guard(["gas","requests"],"requests")
        save("requests",[plan(r)[0] for r in read("gas")],replay)
    elif sys.argv[1]=="predict":
        guard(["gas","reply","answers"],"answers")
        save("answers",[predict(r,v) for r,v in zip(read("gas"),read("reply"),strict=True)],replay)
    else:
        raise ValueError("stage")
