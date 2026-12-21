"""Singlet preparation and independent sector evolution with two couplings.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B orientation.py --verify
"""
from functools import reduce
from itertools import permutations,combinations
from random import Random
import numpy as np
from propagation_model import basis,hamiltonian,phase,check
from singlet import projector

TIMES=np.pi*np.array([0,1/6,1/2,1,1.5,2])
FRACTIONS=(1/4,2/5,1/2,3/4)


def states(n):
    words,_,P,_=projector(n)
    data=[]
    for seed in range(81000+1000*n,81000+1000*n+32):
        rng=Random(seed)
        z=P@np.array([[rng.randrange(-10,11),rng.randrange(-10,11)] for x in words])
        a=z[:,0]+1j*z[:,1]
        data.append(a/np.linalg.norm(a))
    return np.array(data)


def collisions(n):
    if n==6:
        zero=np.array([1,0,0,0])
        one=np.array([0,0,0,1])
        mid=np.array([0,1,1,0])/np.sqrt(2)
        singlet=np.array([0,1,-1,0])/np.sqrt(2)
        triplet=(zero,mid,one)
        # The first pair occupies the low two bits.
        s=reduce(np.kron,[singlet]*3)
        v=np.zeros_like(s)
        for p in permutations(range(3)):
            sign=(-1)**sum(p[i]>p[j] for i,j in combinations(range(3),2))
            v+=sign*reduce(np.kron,[triplet[j] for j in p[::-1]])/np.sqrt(6)
        for weight in FRACTIONS:
            for theta in (0,np.pi/4):
                yield (weight,float(theta)),np.array([
                    np.sqrt(weight)*s+np.sqrt(1-weight)*(sign*np.cos(theta)+1j*np.sin(theta))*v
                    for sign in (1,-1)])
    else:
        assert n==8
        q=np.zeros(16,complex)
        w=np.exp(2j*np.pi/3)
        q[[3,5,6,9,10,12]]=np.array([1,w,w*w,w*w,w,1])/np.sqrt(6)
        u=np.kron(q,q)
        yield (2/3,None),np.array([np.sqrt(2/3)*u+sign*np.sqrt(1/3)*u.conj()
                                    for sign in (1,-1)])


def full(n,a):
    w,_=basis(n,n//2)
    out=np.zeros((len(a),1<<n),complex)
    out[:,w]=a
    return out


def marginal(psi,n,sites):
    order=[n-1-j for j in sites]
    axes=order+[d for d in range(n) if d not in order]
    a=psi.reshape((-1,)+(2,)*n).transpose([0]+[i+1 for i in axes])
    a=a.reshape(len(psi),1<<len(sites),-1)
    return a@a.conj().transpose(0,2,1)


def evolve(n,a,x=0,y=1,second=.5):
    # Exchange on all pairs. The original sector solver uses basis
    # permutations, without the static feature tensors.
    H=hamiltonian(n,n//2,x)+second*(hamiltonian(n,n//2,y)-hamiltonian(n,n//2,None))
    check(a@H,0)
    check(np.sum(abs(a)**2,axis=1),1)
    e,V=np.linalg.eigh(H)
    ops=[(V*np.exp(-1j*t*e))@V.T for t in TIMES]
    return phase(n,a,ops)


def reorder(n,a,order):
    # Return amplitudes on the new labels. order[new] gives old.
    w,_=basis(n,n//2)
    old=sum(((w>>new)&1)<<prior for new,prior in enumerate(order))
    return a[:,np.searchsorted(w,old)]


def matched(n):
    w,_=basis(n,n//2)
    batch=[]
    labels=[]
    for (weight,theta),pair in collisions(n):
        a=pair[:,w]
        check(full(n,a),pair)
        for r in (1,2,3):
            for sites in combinations(range(n),r):
                rho=marginal(pair,n,sites)
                assert check(rho[0],rho[1])<1e-10
        for x,y in permutations(range(n),2):
            order=[x,y]+[j for j in range(n) if j not in (x,y)]
            labels.append(dict(p=weight,theta=theta,order=order))
            batch.extend(reorder(n,a,order))
    return np.array(batch),labels
