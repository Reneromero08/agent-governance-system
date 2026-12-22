"""Blind scalar, trace and reflected spatial predictions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from common import *
from math import lcm
def error(x):
    return arb(0,x.upper())
def cutoff(t,m):
    r=t*((arb(m+1)/m)**2)
    need(r<1,"tail")
    return m*m*t**m/(1-r)
def ballgrid(x):
    return arb(x)/Z+error(arb(1)/Z)
def col(x):
    return Mat([[t] for t in x])
def mul(H,mats):
    return sum((x*M for x,M in zip(H,mats)),Mat(mats[0].nrows(),mats[0].nrows()))
def decode(row):
    G=dict(zip(combinations_with_replacement(U,2),map(Q,row["pair"]),strict=True))
    C=dict(zip(combinations_with_replacement(U,3),map(Q,row["triple"]),strict=True))
    def g(i,j):
        return G[tuple(sorted([i,j]))]
    def gram(v):
        return Mat([[g(i,j) for j in v] for i in v])
    B=[]
    for j in U:
        if gram(B+[j]).det():
            B.append(j)
    d=len(B)
    R=gram(B).inv()
    def moment(n):
        A=Mat([[C[tuple(sorted([i,j,n]))] for j in B] for i in B])
        return R*A
    M={n:moment(n) for n in U}
    need(M[1]==eye(d) and all(M[i]*M[j]==M[j]*M[i] for i,j in combinations(U,2)),"action")
    weights=[k for k in range(2,13,2) if all(M[p]*M[p]-M[p*p]==p**(k-1)*eye(d) for p in [2,3])]
    need(weights==[2],"tail proof applicable only to weight two")
    V=[col([Q(v[i-1]) for i in B]) for v in row["single"]]
    def predict(i,j):
        return str((V[i].transpose()*R*V[j])[0,0])
    pairs=list(combinations(range(4),2))
    answer=dict(d=d,B=B,drop=(gram(U)-col([g(1,i) for i in U])*col(
                [g(1,i) for i in U]).transpose()).rank(),weight=weights[0],
                denominator=lcm(*(int(t.q) for t in G.values())),
                products=[predict(i,j) for i,j in pairs],
                means=[str(V[i][0,0]*V[j][0,0]) for i,j in pairs],
                crossed=[predict(i,3-j) for i,j in pairs])
    def low(i):
        return ballgrid(row["low"][i-1])+error(i*i*cutoff((-2*arb.pi()/60).exp(),411))
    b=arb_mat([[low(i)] for i in B])
    obs=(b.transpose()*arb_mat(R)*b)[0,0]
    H=arb_mat(gram(U))
    possible=[]
    scalar=[]
    def high(N,t):
        x=(-2*arb.pi()*t/N).exp()
        s=arb(t*t)/N
        return [s*x**i for i in U],s*cutoff(x,18)
    for N in range(32,106):
        y,err=high(N,60)
        h=arb_mat([[x] for x in y])
        sq=(h.transpose()*H*h)[0,0]
        sq+=error(err*(2*sq.sqrt()+err))
        if sq.overlaps(obs):
            possible.append(N)
        f=sum(arb(g(1,i))*y[i-1] for i in U)+error(err)
        for sign in [-1,1]:
            if (sign*f).overlaps(low(1)):
                scalar.append([N,sign])
    answer.update(levels=possible,scalar=scalar)
    if len(possible)!=1:
        return answer
    N=possible[0]
    y,err=high(N,60)
    h=sum((arb_mat(M[j])*y[j-1] for j in U),arb_mat(d,d))
    rhs=b+arb_mat([[error(i*i*err)] for i in B])
    v=h.transpose().solve(rhs)
    signed=[]
    for f in v.entries():
        c=(f*d).unique_fmpz()
        if c is None:
            return answer
        signed.append(Q(c,d))
    E=mul((R*col(signed)).entries(),[M[i] for i in B])
    if E*E!=eye(d):
        return answer
    need(trace(E)==signed[0]*d,"regular representation")
    plus=int((d+trace(E))/2)
    answer.update(root=[str(trace(E*M[i])/d) for i in U],plus=plus,minus=d-plus)
    # Freeze the second spatial prediction before any reply.
    y,err=high(N,73)
    def interval(i):
        z=sum(y[j-1]*arb(trace(E*M[i]*M[j])/d) for j in U)+error(i*i*err)
        return [int((z*Z).lower().floor().unique_fmpz()),int((z*Z).upper().ceil().unique_fmpz())]
    answer["second"]=[interval(i) for i in U]
    return answer
if __name__=="__main__":
    guard(["packet"],"sealed")
    results=list(map(decode,load("packet")))
    save("sealed",results)
    print("spatial predictions",sum("second" in r for r in results))
