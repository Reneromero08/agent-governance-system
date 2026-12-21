"""Frozen predictions, paired routing tests and numerical certificates.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B propagation.py --verify
"""
import hashlib
import json
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
from propagation_model import (ensemble,basis,hamiltonian,gates,phase,replace,
                               handedness,pair_checks,check,TIMES,TOL)
from singlet import LOG,SIZES

HERE=Path(__file__).resolve().parent
OUT=HERE/'propagation.json'
FILES=['PROPAGATION_PLAN.md','singlet.py','singlet_check.py','singlet.json',
       'propagation_model.py','propagation.py','propagation_check.py']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def predict(C,k,chi):
    # Output is indexed by time, sample, sender, receiver.
    t=TIMES[:,None,None,None]
    A=np.exp(-2j*t)
    B=np.exp(-.5j*t)
    T=1j*chi
    for i in range(C.shape[1]):
        T[:,i,i]=-C[:,i,k]
    T[:,k,:]=C[:,k,:]
    T[:,:,k]=C[:,:,k]
    return -np.imag(((A+2*B)*C+2*(A-B)*T)/3)


def top(scores):
    a=scores.copy()
    d=np.arange(a.shape[-1])
    a[...,d,d]=-np.inf
    sorted_values=np.sort(a,axis=-1)
    gap=sorted_values[...,-1]-sorted_values[...,-2]
    return np.where(gap>TOL,a.argmax(axis=-1),-1)


def compare(left,right):
    good=(left>=0)&(right>=0)
    return dict(total=int(left.size),strict=int(good.sum()),
                changed=int(((left!=right)&good).sum()),tied=int((~good).sum()))


def rounded(a):
    return np.where(np.abs(a)<1e-11,0,a).round(10).tolist()


def rmse(a):
    return round(float(np.sqrt(np.mean(a*a))),10)


def score(C,uniform,reset,dephased,marked,twins,even):
    count,n,_=C.shape
    remote=~np.eye(n,dtype=bool)
    ranks=top(abs(uniform[2]))
    geometric=compare(ranks,top(abs(C)))
    assert geometric['changed']==0
    nearest=compare(ranks,top(C))
    keep=np.broadcast_to(remote[:,None,:],(n,count,n))
    route=top(abs(marked[:,2]))[keep]
    conjugate=top(abs(twins[:,2]))[keep]
    reference=np.broadcast_to(ranks,(n,count,n))[keep]
    paired=compare(route,conjugate)
    law=compare(reference,route)
    # Include both conjugates for the pair-only error bound.
    irreducible=(marked[:,2]-twins[:,2])*.5
    check(irreducible,marked[:,2]-even[:,2])
    rows=[]
    for t in range(len(TIMES)):
        rows.append(dict(uniform_rms=rmse(uniform[t][:,remote]),
            exchangeable_error=rmse(uniform[t][:,remote]+np.sin(TIMES[t])/(n-1)),
            reset_rms=rmse(reset[t][:,remote]),dephased_reset_rms=rmse(dephased[t][:,remote]),
            pair_floor=rmse((marked[:,t]-twins[:,t])[:,:,remote]/2)))
    return dict(count=count,geometry=geometric,nearest=nearest,changed_law=law,
                conjugation=paired,by_time=rows)


def run(n,history):
    psi,C,seeds=ensemble(n,history)
    pair_checks(n,psi,C)
    size=len(C)
    check(psi@hamiltonian(n,n//2,None),0)
    # Only pass the static distance array to the unmarked predictor.
    d=np.sqrt(np.maximum(0,2-2*C))
    estimated=1-.5*d**2
    u=phase(n,psi,gates(n,n//2))
    uniform=u[:,:size]
    check(u[:,size:],uniform)
    t=TIMES[:,None,None,None]
    check(uniform,np.sin(t)*estimated)
    reset,dep=replace(n,psi)
    check(reset[:,:size],np.eye(n)-np.sin(t/2)**2*estimated)
    check(reset[:,size:],reset[:,:size])
    check(dep[:,:size],dep[:,size:])
    # Relabel old site i by i+1 mod n, at fixed basis conventions.
    w,_=basis(n,n//2)
    take=np.searchsorted(w,((w<<1)&((1<<n)-1))|(w>>(n-1)))
    moved=np.zeros_like(psi[:2])
    moved[:,take]=psi[:2]
    marked=[]
    twins=[]
    even=[]
    angles=[]
    for k in range(n):
        check(psi@hamiltonian(n,n//2,k),0)
        obs=phase(n,psi,gates(n,n//2,k))
        original,other=obs[:,:size],obs[:,size:]
        renamed=phase(n,moved,gates(n,n//2,(k+1)%n))
        check(renamed,np.roll(original[:,:2],(1,1),axis=(2,3)))
        chi=handedness(n,psi[:size],k)
        check(handedness(n,psi[size:],k),-chi)
        midpoint=predict(estimated,k,np.zeros_like(chi))
        check((original+other)*.5,midpoint)
        check(original,predict(estimated,k,chi))
        check(other,predict(estimated,k,-chi))
        marked.append(original)
        twins.append(other)
        even.append(midpoint)
        angles.append(chi)
    marked,twins,even=map(np.array,(marked,twins,even))
    summary={}
    for label,s in [('original',slice(0,128)),('fresh',slice(128,160))]:
        summary[label]=score(C[s],uniform[:,s],reset[:,s],dep[:,s],
                             marked[:,:,s],twins[:,:,s],even[:,:,s])
        print(n,label,summary[label],flush=True)
    # Store every case as C plus the independent triple products. The
    # formulas reconstruct all times. Preserve actual route choices too.
    angles=np.array(angles)
    check(angles,-angles.transpose(2,1,0,3))
    results=[]
    for l in range(size):
        results.append(dict(seed=seeds[l] if l<len(seeds) else 'tetrahedron',
            C=rounded(C[l]),chi=rounded(np.array([angles[k,l,i,j] for i,j,k in combinations(range(n),3)])),
            uniform=top(abs(uniform[2,l])).tolist(),
            marked=top(abs(marked[:,2,l])).tolist(),
            twin=top(abs(twins[:,2,l])).tolist(),
            reset_dephased=rounded(dep[:,l].diagonal(axis1=1,axis2=2).mean(axis=1)),
            measured_example=rounded(np.stack([uniform[:,l,1],reset[:,l,1],dep[:,l,1],
                                   marked[0,:,l,1],twins[0,:,l,1]])) if l in (0,128,160) else None))
    if n==4:
        check(abs(angles[0,-1,1,2]),1/np.sqrt(3))
        assert {results[-1]['marked'][0][1],results[-1]['twin'][0][1]}=={2,3}
    return dict(summary=summary,cases=results)


def main():
    from propagation_check import independent
    assert digest(LOG)=='ae55e20f6b7fd7312ee4c1d191d00668b154889cb0d91f41a0eb43a0e31e0409'
    history=json.loads(LOG.read_text())['sizes']
    data=dict(sources={f:digest(HERE/f) for f in FILES},tolerance=TOL,
              times=['0','pi/6','pi/2','pi'],sizes={})
    for n in SIZES:
        data['sizes'][str(n)]=run(n,history[str(n)]['draws'])
    independent(data)
    doc=json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1]=='--record':
        with OUT.open('x') as f:
            f.write(doc)
    assert OUT.read_text()==doc
    print('Verified',digest(OUT))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--verify'],['--record']):
        raise SystemExit('Use python3 -B propagation.py --verify')
    main()
