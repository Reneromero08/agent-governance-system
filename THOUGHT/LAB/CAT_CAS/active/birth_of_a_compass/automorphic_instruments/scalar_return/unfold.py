"""Recover an integer rotation, signed axes and edges from a single block.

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
def require(x,reason):
    if not x:
        raise ArithmeticError(reason)
@lru_cache(None)
def rotation(n):
    return acb(0,arb(n).log()).exp()
def cluster(v):
    order=sorted(range(len(v)),key=lambda j:float(v[j].mid()))
    groups=[]
    hulls=[]
    for j in order:
        if hulls and hulls[-1].overlaps(v[j]):
            hulls[-1]=hulls[-1].union(v[j])
            groups[-1].append(j)
        else:
            groups.append([j])
            hulls.append(v[j])
    require(all(a<b for a,b in zip(hulls,hulls[1:])),"sorting")
    return groups,hulls
def peel(vals):
    if len(vals)==1:
        return [0],[]
    require(len(vals)%2==0,"odd count")
    dx=vals[1]-vals[0]
    unused=set(range(len(vals)))
    pairs=[]
    while unused:
        j=min(unused)
        unused.remove(j)
        mates=[k for k in unused if (vals[k]-vals[j]).overlaps(dx)]
        require(len(mates)==1,"pairing")
        k=mates[0]
        unused.remove(k)
        dx=dx.intersection(vals[k]-vals[j])
        pairs.append((j,k))
    bits,dist=peel([vals[j] for j,k in pairs])
    sequence=[0]*len(vals)
    for (j,k),b in zip(pairs,bits):
        sequence[j],sequence[k]=2*b,2*b+1
    return sequence,[dx]+dist
def decode(cloud):
    v=[acb(arb(x,1),arb(y,1))/budget for x,y in cloud]
    midpoint=sum(v)/len(v)
    points=[z-midpoint for z in v]
    M=sum(z*z for z in points)/len(v)
    candidates=[n for n in range(2,6001) if (M*rotation(n)*rotation(n)).imag.contains(0)]
    info=dict(candidates=candidates)
    try:
        require(len(candidates)==1,"rotation")
        z=[p*rotation(candidates[0]) for p in points]
        require(not any(a.overlaps(b) for a,b in combinations(z,2)),"overlap")
        axes=[cluster([u.real for u in z]),cluster([u.imag for u in z])]
        require(len(axes[0][0])*len(axes[1][0])==len(z),"clusters")
        words=[0]*len(z)
        lengths=[]
        for A,V in axes:
            for group in A:
                p=[z[j].imag if lengths else z[j].real for j in group]
                x=p[0]
                for t in p[1:]:
                    require(x.overlaps(t),"intersection")
                    x=x.intersection(t)
            bits,dist=peel(V)
            lengths.append([[int((d.lower()*budget).floor().unique_fmpz()),
                             int((d.upper()*budget).ceil().unique_fmpz())] for d in dist])
            for group,b in zip(A,bits):
                for j in group:
                    words[j]=words[j]*len(A)+b
        require(sorted(words)==list(range(len(z))),"words")
        edges=[[i,j] for i,j in combinations(range(len(z)),2) if (words[i]^words[j]).bit_count()==1]
        info.update(spans=lengths,words=words,edges=edges)
    except ArithmeticError as exc:
        info["unresolved"]=str(exc)
    return info
if __name__=="__main__":
    guard(["clouds"],"graphs")
    rows=list(map(decode,load("clouds")))
    print("blocks",len(rows),"abstentions",[x for x in rows if "unresolved" in x])
    save("graphs",rows)
