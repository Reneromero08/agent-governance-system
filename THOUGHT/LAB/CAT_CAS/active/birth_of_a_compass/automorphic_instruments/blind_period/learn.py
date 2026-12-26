"""Compare imaginary shifts before solving for an unknown rational multiplier.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from interface import *
from flint import acb_mat as M
from collections import Counter


def G(s,e,h):
    return ((s+h).gamma()*(-s*(2*R.pi()).log()).exp())**e if e else C(1)


def poly(cs,x):
    v=C(0)
    for c in reversed(cs):
        v=v*x+c
    return v


@lru_cache(None)
def phases(p):
    return [(n,C(0,-2*R.pi()*R(n).log()/R(p).log()).exp())
            for n in range(1,4097) if n%p]


def rational(X,Y,p,k,d):
    # Z D = H. Choose D monic, recover its coefficients and those of H.
    z=[y/x**d for x,y in zip(X,Y)]
    size=2*d+1
    rows=[[x**j for j in range(d+1)]+[-v*x**j for j in range(d)] for x,v in zip(X,z)]
    rhs=[[v*x**d] for x,v in zip(X,z)]
    try:
        fit=M(rows[:size]).solve(M(rhs[:size]))
    except ZeroDivisionError:
        return None
    U=[fit[j,0] for j in range(d+1)]
    D=[fit[j,0] for j in range(d+1,size)]+[C(1)]
    if not abs(U[0]).contains(1) or U[0].contains(0):
        return None
    A=[C(1)]+[u/U[0] for u in U[1:]]
    if A[-1].contains(0):
        return None
    if any(not (D[d-j]*p**(j*k)).overlaps(a.conjugate()) for j,a in enumerate(A)):
        return None
    for x,y in zip(X,Y):
        q=poly([a.conjugate() for a in A],1/(p**k*x))
        if q.contains(0) or not (y*q).overlaps(U[0]*poly(A,x)):
            return None
    return dict(degree=d,phase=envelope(U[0]),factor=list(map(envelope,A)))


def candidates(banks):
    s=grid()
    n=len(s)
    right,other=[[list(map(read,row)) for row in bank] for bank in banks]
    need(all(not x.contains(0) for bank in [right,other] for row in bank for x in row),"zero")
    events=Counter()
    found=[[] for row in right]
    for k in K:
        for e,h in [(0,0),(1,0),(1,1),(2,0),(2,1)]:
            gamma=[G(z,e,h)/G(k-z,e,h) for z in s]
            for anti in (False,True):
                lo=((k-1)*2+int(anti))*n
                denoms=[[x.conjugate() if anti else x for x in row[lo:lo+n]] for row in other]
                for i,r in enumerate(right):
                    top=[a*b for a,b in zip(r,gamma)]
                    for j,den in enumerate(denoms):
                        y=[a/b for a,b in zip(top,den)]
                        for l,p in enumerate(PRIMES):
                            events["hypotheses"]+=1
                            step=y[5+2*l]/y[0]
                            if not abs(step).contains(1):
                                continue
                            events["unit"]+=1
                            if not (step*y[1]).overlaps(y[6+2*l]):
                                continue
                            events["period"]+=1
                            for N,target in phases(p):
                                if not step.overlaps(target):
                                    continue
                                events["scale"]+=1
                                X=[(-z*R(p).log()).exp() for z in s]
                                Y=[v*((z-R(k)/2)*R(N).log()).exp() for v,z in zip(y,s)]
                                for d in range(3):
                                    law=rational(X,Y,p,k,d)
                                    if law:
                                        events["fitted"]+=1
                                        found[i].append(dict(left=j,anti=anti,k=k,e=e,h=h,p=p,N=N,**law))
    print(dict(events),Counter(map(len,found)),flush=True)
    return found,dict(events)


def plan(banks):
    found,events=candidates(banks)
    need(all(sorted(g["anti"] for g in r)==[False,True] for r in found),"nonunique fit")
    ordered=[sorted(r,key=lambda a:a["anti"]) for r in found]
    n=len(ordered)
    edges=[[u["left"] for u in row] for row in ordered]
    need(all(sorted(xs)==list(range(n)) for xs in zip(*edges)),"unmatched")
    # Two permutations decompose into independent alternating cycles.
    nxt={a:b for a,b in edges}
    cycles=[]
    while nxt:
        j=next(iter(nxt))
        cycle=[]
        while j in nxt:
            cycle.append(j)
            j=nxt.pop(j)
        need(j==cycle[0],"cycle")
        cycles.append(cycle)
    ref=[r[-1][1] for r in banks[1]]
    options=[(min(abs(ref[a]),abs(ref[b])),i) for i,(a,b) in enumerate(edges) if ref[a]*ref[b]<0]
    margin,i=max(options)
    need(margin>1,"no distinct signs")
    return dict(laws=ordered,stages=events,cycles=cycles,request=i,
                signs=[1 if ref[j]>0 else -1 for j in edges[i]],margin=margin)


if __name__=="__main__":
    guard(["banks"],"choices")
    save("choices",plan(load("banks")))
