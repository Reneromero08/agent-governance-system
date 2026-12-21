"""Local prediction using only static invariant moments on at most four modes.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B orientation.py --verify
"""
from functools import lru_cache,reduce
from itertools import combinations,permutations
import numpy as np
from singlet_check import X,Y,Z,I
from propagation_model import check
from orientation_model import TIMES,marginal

AXES=(X,Y,Z)


def product(n,indices,axes):
    factors=[I]*n
    for i,k in zip(indices,axes):
        factors[i]=AXES[k]
    return reduce(np.kron,factors)


def spin(n,i):
    return np.array([product(n,[i],[k])/2 for k in range(3)])


@lru_cache(None)
def observables(length,source,target,second):
    # Row-major vectorization of the operator O on sender and marks.
    r=length-int(target==length-1 and target>=2 and target!=source)
    assert source<r and r in (2,3)
    d=1<<r
    eye=np.eye(d)
    J=sum(spin(r,i) for i in range(r))
    K=spin(r,0)+second*spin(r,1)
    L=np.zeros((d*d,d*d),complex)
    for j,k in zip(J,K):
        adj=np.kron(j,eye)-np.kron(eye,j.T)
        L+=adj@adj/2+np.kron(k,eye)@adj
    check(L,L.conj().T)
    val,V=np.linalg.eigh(L)
    origin=product(r,[source],[2]).ravel()
    weights=V.conj().T@origin
    obs=[]
    for t in TIMES:
        op=(V@(np.exp(-1j*t*val)*weights)).reshape(d,d)
        if r<length:
            op=np.kron(op,I)
        M=product(length,[target],[2])@op
        obs.append((M.conj().T-M)/(2j))
    return np.array(obs)


@lru_cache(None)
def templates(length):
    # Each invariant density equals sum(moment * template) / 2**length.
    # Pauli ordering here is XYZ. Swapping Y and Z reverses the old sign.
    sensors=[np.eye(2**length)]
    shapes=[sensors[0]]
    for i,j in combinations(range(length),2):
        sensors.append(product(length,[i,j],[2,2]))
        shapes.append(sum(product(length,[i,j],[a,a]) for a in range(3)))
    count2=len(sensors)
    for sites in combinations(range(length),3):
        sensors.append(product(length,sites,[0,1,2]))
        shapes.append(sum((-1)**sum(p[i]>p[j] for i,j in combinations(range(3),2))*
                          product(length,sites,p) for p in permutations(range(3))))
    count3=len(sensors)
    if length==4:
        for partner in (1,2,3):
            pair=[0,partner]
            rest=[j for j in range(4) if j not in pair]
            sensors.append(product(4,pair+rest,[0,0,2,2]))
            shapes.append(sum(product(4,pair+rest,[i,i,j,j]) for i in range(3) for j in range(3)))
    return np.array(sensors),np.array(shapes)/(2**length),count2,count3


def moments(rho,length):
    sensors,shapes,m,h=templates(length)
    values=np.einsum('bij,kji->bk',rho,sensors).real
    check(np.einsum('bk,kij->bij',values,shapes),rho)
    return values,m,h


def infer(values,length,source,target,second):
    # Only receives local measured numbers. No global state or route.
    _,shapes,m,h=templates(length)
    obs=observables(length,source,target,second)
    weights=np.einsum('kij,tji->kt',shapes,obs).real
    return (weights.T@values.T,weights[:h].T@values[:,:h].T)


def complete_four(rho):
    # Derive the missing fourth moments from three modes for N=4 only.
    a=rho.reshape(-1,8,2,8,2).trace(axis1=2,axis2=4)
    values,_,_=moments(a,3)
    reduced=np.einsum('bk,kij->bij',values,templates(3)[1])
    sensors=templates(4)[0]
    result=[]
    for op in sensors:
        for axis in [I,X,Y,Z]:
            A=np.einsum('iajb,ba->ij',op.reshape(8,2,8,2),axis)/2
            if np.any(A):
                right=np.eye(8) if axis is I else -sum(
                    reduce(np.kron,[axis if m==k else I for m in range(3)]) for k in range(3))
                result.append(np.einsum('bij,ji->b',reduced,A@right).real)
                break
    return np.array(result).T
