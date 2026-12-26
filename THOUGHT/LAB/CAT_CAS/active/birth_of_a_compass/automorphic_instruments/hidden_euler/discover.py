"""Recover a discrete simultaneous eigenbasis from anonymous adjacency only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
import numpy as np
from random import Random


def path(A,B,x):
    return sorted(k for j in A[x] for k in B[j])


def failure(A,others):
    for i,B in enumerate(others):
        for x in range(len(A)):
            if path(A,B,x)!=path(B,A,x):
                return [i,x]
    return None


def commute_control(moves):
    if len(moves)<2:
        return "unavailable"
    n=len(moves[0])
    ids=list(range(n))
    Random(123456).shuffle(ids)
    fake=[[] for _ in ids]
    for i,row in enumerate(moves[0]):
        fake[ids[i]]=sorted(ids[j] for j in row)
    return failure(fake,moves[1:])


def solve(bank):
    n=len(bank[0])
    need(all(len(A)==n and len(set(map(len,A)))==1 for A in bank),"degree")
    moves=[A for A in bank if any(set(r)-{i} for i,r in enumerate(A))]
    fault=commute_control(moves)
    root={i for A in moves for i,r in enumerate(A) if len(r)==2 and r[0]==r[1]}
    if len(root)!=1:
        return dict(error="origin",control=fault)
    o=root.pop()
    w=[1 if x==o else 2 for x in range(n)]
    h=sum(w)
    rng=Random(781)
    M=np.zeros((n,n))
    for A in bank:
        coef=rng.uniform(-1,1)
        for i,row in enumerate(A):
            for j in row:
                need(w[i]*row.count(j)==w[j]*A[j].count(i),"balance")
                M[i,j]+=coef
    r=np.sqrt(np.array(w))
    B=M*r[:,None]/r[None,:]
    eig,V=np.linalg.eigh((B+B.T)/2)
    F=V.T/r[None,:]
    if np.min(np.abs(F[:,o]))<1e-11:
        return dict(error="blind eigenvector",control=fault)
    F=F/F[:,o:o+1]
    T=np.rint(np.arccos(np.clip(F,-1,1))*h/(2*np.pi)).astype(np.int64)
    Z=np.cos(2*np.pi*T/h)
    precision=float(np.max(np.abs(Z-F)))
    if precision>1e-6:
        return dict(error="proposal",control=fault)
    signatures=[]
    for A in bank:
        if len(A[o])<2:
            need(all(not r or r==[i] for i,r in enumerate(A)),"unit")
            continue
        need(A[o][0]==A[o][1],"double")
        d=T[:,A[o][0]]
        signatures.append(d)
        x=(T+d[:,None])%h
        y=(T-d[:,None])%h
        x=np.minimum(x,h-x)
        y=np.minimum(y,h-y)
        u=T[:,[a for a,b in A]]
        v=T[:,[b for a,b in A]]
        need(np.array_equal(x+y,u+v) and np.array_equal(np.minimum(x,y),np.minimum(u,v)),
             "addition identity")
    need(len(set(zip(*signatures)))==n,"joint collision")
    need(np.all(T[:,o]==0) and np.max(T)<n and np.min(T)==0,"normalization")
    modes=sorted(T.tolist())
    need(not any(modes[0]),"mass")
    return dict(root=o,total=h,phase=modes,control=fault)


if __name__=="__main__":
    guard(["blind"],"basis")
    data=[]
    for A in load("blind"):
        out=solve(A)
        print(len(A[0]),out.get("error","ok"),out["control"],flush=True)
        data.append(out)
    save("basis",data)
