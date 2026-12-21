"""Independent spin, partial trace, and partial transpose checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B singlet.py --verify
"""
from itertools import combinations
from math import comb
import numpy as np

I=np.eye(2)
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1,-1])
AXES=np.array([X,Y,Z])
OBS=np.array([np.kron(a,b) for a in AXES for b in AXES])
TOL=2e-11


def close(a,b):
    assert np.max(np.abs(a-b))<TOL


def projector_check(n,words,K,scale):
    # Kernel of total raising on the balanced sector. Check the rank
    # independently by a numerical spectral decomposition.
    rows=[x for x in range(1<<n) if x.bit_count()==n//2-1]
    R=np.array([[int((x&y)==x) for y in words] for x in rows],dtype=np.int64)
    assert not (R@K).any()
    vals,vec=np.linalg.eigh(R.T@R)
    zero=vec[:,vals<1e-9]
    assert zero.shape[1]==len(words)-comb(n,n//2-1)
    close(zero@zero.T,K/scale)


def reduce(psi,n,sites):
    # Low-order bit is site zero. Factor as observed sites by environment.
    dims=[n-1-i for i in sites]
    a=psi.reshape([2]*n).transpose(dims+[d for d in range(n) if d not in dims])
    a=a.reshape(2**len(sites),-1)
    return a@a.conj().T


def partial(rho):
    return rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)


def tomography(n,words,amp,K,scale,weights,C,total,edges):
    p=weights/total
    u=np.array(words)
    if amp is not None:
        psi=np.zeros(1<<n,dtype=complex)
        psi[u]=(amp[:,0]+1j*amp[:,1])/np.sqrt(total)
        close(abs(psi[u])**2,p)
        for i in range(n):
            close(reduce(psi,n,[i]),I/2)
    else:
        rho=K/np.trace(K)
        close(np.diag(rho),p)
        close(rho@rho,rho*scale/np.trace(K))
    assert abs(p.sum()-1)<TOL
    for i in range(n):
        close(np.bincount((u>>i)&1,weights=p),[0.5,0.5])
    pairs=list(combinations(range(n),2))
    marginals=[]
    diagonal=[]
    for i,j in pairs:
        key=2*((u>>i)&1)+((u>>j)&1)
        diagonal.append(np.diag(np.bincount(key,weights=p,minlength=4)))
        if amp is not None:
            r=reduce(psi,n,[i,j])
        else:
            env=u&~((1<<i)|(1<<j))
            a,b=np.where(env[:,None]==env[None,:])
            r=np.zeros((4,4))
            np.add.at(r,(key[a],key[b]),rho[a,b])
        marginals.append(r)
    q=np.array(marginals)
    z=np.array(diagonal)
    close(np.diagonal(q,axis1=1,axis2=2),np.diagonal(z,axis1=1,axis2=2))
    c=np.array([C[i,j]/total for i,j in pairs])
    certified=[]
    for t in (0,.5,1):
        reduced=t*q+(1-t)*z
        # Check both marginals and all nine two-qubit Pauli products.
        r=reduced.reshape(-1,2,2,2,2)
        close(r.trace(axis1=1,axis2=3),I/2)
        close(r.trace(axis1=2,axis2=4),I/2)
        vals=np.einsum('pij,kji->pk',reduced,OBS).reshape(-1,3,3)
        close(vals,c[:,None,None]*np.diag([t,t,1]))
        assert np.min(np.linalg.eigvalsh(reduced))>=-TOL
        pt=r.transpose(0,1,4,3,2).reshape(-1,4,4)
        smallest=np.linalg.eigvalsh(pt)[:,0]
        close(np.minimum(0,smallest),np.minimum(0,(1+c-2*t*abs(c))/4))
        if t==1:
            certified=[list(pairs[i]) for i,v in enumerate(smallest) if v < -TOL]
        if t==0:
            assert min(smallest)>=-TOL
        for k,scale_axis in enumerate([t,t,1]):
            gram=np.eye(n)
            for (i,j),v in zip(pairs,vals[:,k,k]):
                gram[i,j]=gram[j,i]=v.real
            close(gram,scale_axis*C/total+(1-scale_axis)*np.eye(n))
            close(gram.sum(),(1-scale_axis)*n)
            assert np.linalg.eigvalsh(gram)[0]>=-TOL
    assert certified==edges
    # Independent product of the local states.
    product=np.kron(I/2,I/2)
    close(np.einsum('ij,kji->k',product,OBS),np.zeros(9))
    close(np.linalg.eigvalsh(partial(product)),.25)


def ghz():
    # An entangled state indistinguishable from its separable dephasing
    # by any one- or two-site measurement, including joint pair tomography.
    n=6
    psi=np.zeros(1<<n)
    psi[0]=psi[-1]=1/np.sqrt(2)
    for i in range(n):
        close(reduce(psi,n,[i]),I/2)
    for pair in combinations(range(n),2):
        close(reduce(psi,n,pair),np.diag([.5,0,0,.5]))
    rho=np.outer(psi,psi)
    mix=np.diag(np.diag(rho))
    parity=X
    for _ in range(n-1):
        parity=np.kron(parity,X)
    close(np.trace(rho@parity),1)
    close(np.trace(mix@parity),0)
    return dict(n=n,identical_pairs=comb(n,2),X_parity=[1,0])
