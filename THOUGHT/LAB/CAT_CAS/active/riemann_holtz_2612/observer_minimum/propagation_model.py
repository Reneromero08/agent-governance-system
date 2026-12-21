"""Independent evolution from basis permutations, with no distance input.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B propagation.py --verify
"""
from functools import lru_cache
from itertools import combinations
from random import Random
import numpy as np
from singlet import projector

TIMES=np.array([0,np.pi/6,np.pi/2,np.pi])
TOL=1e-9


def check(x,y):
    err=float(np.max(np.abs(x-y)))
    assert err<TOL,err
    return err


@lru_cache(None)
def basis(n,weight):
    w=np.array([x for x in range(1<<n) if x.bit_count()==weight])
    z=1-2*((w[:,None]>>np.arange(n))&1)
    return w,z


def ensemble(n,records):
    words,z,P,_=projector(n)
    w,signs=basis(n,n//2)
    assert np.array_equal(words,w) and np.array_equal(signs,z)
    seeds=[r['seed'] for r in records]+[61000+1000*n+j for j in range(32)]
    assert len(set(seeds))==160
    states=[]
    for seed in seeds:
        rng=Random(seed)
        v=P@np.array([[rng.randrange(-10,11),rng.randrange(-10,11)] for _ in w])
        psi=v[:,0]+1j*v[:,1]
        states.append(psi/np.linalg.norm(psi))
    if n==4:
        omega=np.exp(2j*np.pi/3)
        states.append(np.array([1,omega,omega**2,omega**2,omega,1])/np.sqrt(6))
    a=np.array(states)
    C=(z.T*abs(a[:,None,:])**2)@z
    for r,c in zip(records,C):
        check(c,np.array(r['correlation_numerators'])/r['denominator'])
    if n==4:
        check(C[-1],(4*np.eye(4)-1)/3)
    check(C.sum(axis=-1),0)
    return np.concatenate([a,a.conj()]),C,seeds


def hamiltonian(n,weight,k):
    # P_ij = 2 S_i.S_j + I/2. All unordered pairs, no input graph.
    w,z=basis(n,weight)
    eye=np.eye(len(w))
    H=n*(4-n)*eye/8
    if k is not None:
        H+=(4-n)*eye/4
    for i,j in combinations(range(n),2):
        flips=(z[:,i]!=z[:,j])*((1<<i)|(1<<j))
        dest=np.searchsorted(w,w^flips)
        H[dest,np.arange(len(w))]+=.5*(1+int(k in (i,j)))
    check(H,H.T)
    return H


def gates(n,weight,k=None):
    H=hamiltonian(n,weight,k)
    E,V=np.linalg.eigh(H)
    assert min(E)>-TOL
    gates=[(V*np.exp(-1j*t*E))@V.T for t in TIMES]
    check(gates[0],np.eye(len(H)))
    for U in gates[1:]:
        check(U@U.conj().T,np.eye(len(H)))
    return gates


def phase(n,psi,ops):
    # Explicitly evolve both encoded alternatives, then apply Born's rule.
    _,z=basis(n,n//2)
    encoded=psi[:,None,:]*(1+1j*np.array([1,-1])[:,None,None,None]*z.T)/np.sqrt(2)
    out=[]
    for U in ops:
        probs=abs(encoded.reshape(-1,len(U))@U.T)**2
        check(probs.sum(axis=1),1)
        means=(probs@z).reshape(2,len(psi),n,n)
        out.append((means[0]-means[1])/2)
    d=np.array(out)
    check(d[0],0)
    check(d.sum(axis=-1),0)
    # For the dephased ensemble there are no coherences to evolve.
    check(abs(encoded[0])**2,abs(encoded[1])**2)
    return d


def replace(n,psi):
    # Trace the old sender out by summing the two incoherent old-bit
    # branches. Move each to the sector for the new computational bit.
    w,z=basis(n,n//2)
    mid=n//2
    blocks={m:gates(n,m) for m in (mid-1,mid,mid+1)}
    result=np.zeros((2,len(TIMES),len(psi),n,n))
    for i in range(n):
        for old in (0,1):
            subset=np.where(z[:,i]==1-2*old)[0]
            part=psi[:,subset]
            for new in (0,1):
                m=mid+new-old
                sector,sign=basis(n,m)
                cols=np.searchsorted(sector,w[subset]^((1<<i)*(new^old)))
                for t,U in enumerate(blocks[m]):
                    A=U[:,cols]
                    pure=abs(part@A.T)**2
                    diagonal=abs(part)**2@(abs(A)**2).T
                    for j,dist in enumerate((pure,diagonal)):
                        check(dist.sum(axis=1),.5)
                        result[j,t,:,i,:]+=(.5-new)*(dist@sign)
    check(result[:,0],np.eye(n))
    check(result.sum(axis=-1),1)
    return result


def handedness(n,psi,k):
    # Each entry is a static three-mode product measured on the input.
    # For i,j,k distinct it is <X_i Z_j Y_k>. Other entries are unused.
    w,z=basis(n,n//2)
    chi=np.zeros((len(psi),n,n))
    for i in range(n):
        if i==k:
            continue
        cols=np.where(z[:,i]!=z[:,k])[0]
        dest=np.searchsorted(w,w[cols]^((1<<i)|(1<<k)))
        terms=psi[:,dest].conj()*psi[:,cols]*(1j*z[cols,k])
        for j in range(n):
            if j not in (k,i):
                val=terms@z[cols,j]
                check(val.imag,0)
                chi[:,i,j]=val.real
    check(chi+chi.transpose(0,2,1),0)
    return chi


def pair_checks(n,psi,C):
    # Reconstruct every two-mode density matrix independently of C.
    w,_=basis(n,n//2)
    for i,j in combinations(range(n),2):
        a=np.zeros((len(psi),4,1<<(n-2)),complex)
        bits=((w>>i)&1)*2+((w>>j)&1)
        _,env=np.unique(w&~((1<<i)|(1<<j)),return_inverse=True)
        a[:,bits,env]=psi
        rho=a@a.conj().transpose(0,2,1)
        obs=np.array([[1,0,0,0],[0,-1,2,0],[0,2,-1,0],[0,0,0,1]])
        expected=(np.eye(4)+C[:,i,j,None,None]*obs)/4
        check(rho[:len(C)],expected)
        check(rho[len(C):],expected)
