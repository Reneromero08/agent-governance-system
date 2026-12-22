"""Seek pointwise products, periodicity and a determining set of side probes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["mirrors"],"acts")
def infer(t):
    M=Mat([[R(a) for a in row] for row in t["matrix"]])
    m=M.nrows()
    S=range(m)
    o,=[j for j in S if all(M[i,j]>0 for i in S)]
    V=Mat([[M[i,j]*M[o,o]/(M[o,j]*M[i,o]) for j in S] for i in S])
    pairs=list(combinations_with_replacement(S,2))
    A=V.inv()*Mat([[2*V[i,a]*V[i,b] for a,b in pairs] for i in S])
    table=[[[] for _ in S] for _ in S]
    for l,(a,b) in enumerate(pairs):
        ids=[]
        for j in S:
            v=A[j,l].unique_fmpz()
            need(v is not None and 0<=v<=2,"non-integral product")
            ids.extend([j]*int(v))
        need(len(ids)==2,"multiplicity")
        table[a][b]=table[b][a]=ids
    def walk(a):
        u,v=o,a
        found=[o]
        for _ in range(2*m):
            found.append(v)
            z=table[v][a].copy()
            z.remove(u)
            u,v=v,z[0]
            if v==o:
                return found
        raise ValueError("no period")
    w={i:walk(i) for i in S if i!=o}
    p,=set(map(len,w.values()))
    need(all(p%v for v in range(2,isqrt(p)+1)),"prime period")
    a=min(w)
    b=min(set(S)-set(w[a]))
    c=table[a][b][0]
    def unit(i):
        return [int(j==i) for j in S]
    def reduce(rows):
        piv={}
        for row in rows:
            for i in S:
                if row[i]%p==0:
                    continue
                if i in piv:
                    row=[(x-row[i]*y)%p for x,y in zip(row,piv[i])]
                else:
                    piv[i]=[(x*pow(row[i],-1,p))%p for x in row]
                    break
        return list(piv.values())
    eq=[]
    for i,j in pairs:
        x,y=table[i][j]
        eq.append([int(x==l)+int(y==l)-2*int(i==l)-2*int(j==l) for l in S])
    B=reduce(eq)
    reads=[a,b,c]
    need(len(reduce(B+list(map(unit,reads))))==m,"not enough")
    print("origin",o,"period",p,"free phase dimensions",m-len(B),"requests",reads)
    return dict(origin=o,period=p,products=table,queries=reads,rows=B)
save("acts",list(map(infer,load("mirrors"))))
