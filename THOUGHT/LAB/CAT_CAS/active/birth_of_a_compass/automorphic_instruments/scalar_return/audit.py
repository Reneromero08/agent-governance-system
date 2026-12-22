"""Grade an already sealed tree against direct path images on all actual lifts.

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
from paths import Space
from verify import merel
from fixed import cover

def spectrum(T,d):
    # Deliberately start from different primes. Use the null spaces of
    # irreducible polynomial factors to project in the path representation.
    for j in range(81):
        A=T(3)+j*T(5)
        fac=A.charpoly().factor()[1]
        if all(n==1 for _,n in fac):
            break
    else:
        raise ValueError("oracle generator")
    I=eye(d)
    powers=[I]
    for _ in range(d):
        powers.append(A*powers[-1])
    columns=[]
    degrees=[]
    for f,_ in fac:
        F=sum((b*p for b,p in zip(list(f),powers)),0*I)
        R,n=F.rref()
        pivots=[next(i for i in range(d) if R[k,i]) for k in range(n)]
        need(d-n==f.degree(),"eigenspace")
        degrees.append(d-n)
        for i in range(d):
            if i not in pivots:
                v=[Q(int(i==h)) for h in range(d)]
                for row,t in enumerate(pivots):
                    v[t]=-R[row,i]
                columns.append(v)
    V=Mat(columns).transpose()
    inv=V.inv()
    for word in product((-1,1),repeat=len(degrees)):
        signs=[v for k,v in zip(degrees,word) for _ in range(k)]
        S=V*Mat([[b*int(i==k) for i,b in enumerate(signs)] for k in range(d)])*inv
        need(S*S==I,"sign")
        yield j,S

def verify(n,m,policy):
    space=Space(n)
    d=space.d
    T=lru_cache(None)(space.op)
    need(n==m["N"] and m["d"]==d and m["e"]==1,"level and dimension")
    need(12*d==n+1-6*(n%4==1)-8*(n%3==1),"genus")
    base=list(range(1,23))
    J=[merel(space,t) for t in base]
    need(all(x==T(i) for i,x in zip(base,J,strict=True)),"Merel")
    G=[[str(dot(x,y)) for y in J] for x in J]
    need(G==m["gram"],"geometry")
    E=-space.fricke()
    need(E==T(n) and E*E==eye(d),"root")
    need([str(dot(E,t)) for t in J]==m["root"] and 2*m["plus"]==d+trace(E),"reflection")
    targets=[]
    for p,q in combinations_with_replacement(primes,2):
        truth=trace(T(p*q))/d
        targets.append([p,q,str(truth),trace(T(p))*trace(T(q))/d**2==truth])
    need([z[:3] for z in targets]==m["products"],"future")
    branches={}
    for j,S in spectrum(T,d):
        need(S*E==E*S and all(S*t==t*S for t in J),"commuting")
        v=tuple(str(dot(S,t)) for t in J)
        need(v not in branches,"alias")
        branches[v]=(int((d+trace(E*S))/2),[dot(S,T(k)) for k in range(1,57)])
    need(len(branches)*len(sizes)==len(m["options"]),"catalogue")
    need(all(gcdprime(r)==r for r in sizes),"old primes")
    intervals=[[] for _ in heights]
    cases=[]
    for c in m["options"]:
        r=c["r"]
        plus,weights=branches[tuple(c["signed"])]
        need(c["plus"]==plus,"lift signs")
        row=[]
        for i,h in enumerate(heights):
            x=(-2*pi*r/h).exp()
            # The base at height 1/h is uniformly tiny by full reflection.
            q=(-2*pi*h/n).exp()
            b=arb(h*h)/n*tail(q,1)
            val=(r*sum(arb(t)*x**k for k,t in enumerate(weights,1))+err(b+r*tail(x,57)))*budget
            row.append(val+err(arb(1)))
            # Relax the intervals for a lower bound. Even a threshold uniquely
            # resolving two endpoints needs ceil(low+1) <= t < ceil(high-1).
            intervals[i].append([int((val.upper()-1).ceil().unique_fmpz()),
                                 int((val.lower()+1).ceil().unique_fmpz())])
        cases.append(row)
    fixed=policy["fixed"]
    signatures=[]
    def bit(z,t):
        return 0 if z<=t else 1 if z>t else None
    depths=[]
    for a,row in enumerate(cases):
        choice=policy["tree"]
        depth=0
        while len(choice)>1:
            i,t,L,R=choice
            result=bit(row[i],t)
            need(result is not None,"noisy question")
            choice=R if result else L
            depth+=1
        need(choice==[a],"identification")
        depths.append(depth)
        signatures.append([bit(row[i],t) for i,t in fixed])
    for a,b in combinations(signatures,2):
        need(any(u!=v and None not in [u,v] for u,v in zip(a,b)),"fixed")
    need(max(depths)==(len(cases)-1).bit_length(),"adaptive minimum")
    lower=cover(intervals)
    need(len(lower[0])<=len(fixed),"sandwich")
    print(n,d,j,len(cases),max(depths),len(lower[0]),len(fixed),sum(t[3] for t in targets),flush=True)
    return dict(n=n,d=d,operator=j,targets=targets,depths=depths,
                fixed_lower=len(lower[0]),fixed_upper=len(fixed),nodes=lower[2])

if __name__=="__main__":
    need(Path("policies.sha256").exists(),"unsealed")
    save("grade",[verify(*args) for args in zip(load("key"),load("model"),load("policy"),strict=True)])
