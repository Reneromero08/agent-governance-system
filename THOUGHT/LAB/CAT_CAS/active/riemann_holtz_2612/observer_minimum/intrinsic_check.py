"""Check spectral bounds, symmetry witnesses and a second intertwiner.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B intrinsic_check.py
"""
from intrinsic import BASE, laws
from itertools import combinations
import json
import numpy as np

assert __debug__


def check(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-8,rtol=0)


def bounds(step):
    # Use vertices, edge midpoints and triangles rather than phase gaps.
    z = np.linalg.eigvals(step)
    if np.isrealobj(step):
        z = z.real.astype(complex)
    upper = max(abs(z))**2
    low = min(abs(z))**2
    for a,b in combinations(z,2):
        if np.isrealobj(step) and a.real*b.real <= 0:
            low = 0
        else:
            low = min(low,abs((a+b)/2)**2)
    if not np.isrealobj(step):
        for triple in combinations(z,3):
            mat = np.vstack([np.real(triple),np.imag(triple),np.ones(3)])
            if abs(np.linalg.det(mat))>1.e-9:
                if min(np.linalg.solve(mat,[0,0,1]))>=-1.e-10:
                    low = 0
                    break
    return [low,abs(np.mean(z))**2,upper]


def sign_flip(u):
    return np.eye(len(u))-2*np.outer(u,u)/np.dot(u,u)


def verify_record(u,r):
    d,q = len(u),r['q']
    assert d==q*q
    identity = np.eye(d)
    # Direct signed permutation in the copying coordinates.
    c = identity.copy()
    c[0,0] = -1
    for j in range(1,q):
        c[[j,j*q+j]] = c[[j*q+j,j]]
    w = np.zeros(q)
    w[:2] = np.sqrt([q+1,q-1])/np.sqrt(2*q)
    alone = np.kron(sign_flip(w),np.eye(q))
    # Match negative normals in each B column by a reflection.
    transform = np.zeros((d,d))
    for b in range(q):
        v = np.eye(q)[0]
        if b:
            v = (v-np.eye(q)[b])/np.sqrt(2)
        transform[b::q,b::q] = sign_flip(w-v)
    check(c@transform,transform@alone)
    x = np.zeros(d)
    x[:q] = 1/np.sqrt(q)
    # Align the same product launch by correcting inside each eigenspace.
    for sign in [1,-1]:
        delta = (identity+sign*c)@(transform@x-x)/2
        if np.linalg.norm(delta)>1.e-10:
            transform = sign_flip(delta)@transform
    check(transform.T@transform,identity)
    check(transform@x,x)
    check(c@transform,transform@alone)
    # Move both coordinate systems into the supplied law's actual basis.
    val,phys = np.linalg.eigh(u)
    eig,copy = np.linalg.eigh(c)
    check(val,eig)
    f = phys@copy.T
    g = f@transform
    check(f.conj().T@u@f,c)
    check(g.conj().T@u@g,alone)
    check(u@u,identity)
    check(f@x,g@x)
    check(abs(np.vdot(f@x,u@f@x))**2,r['squared_overlap'])
    assert r['same_trajectory'] and not r['same_labeled_branches']
    assert np.linalg.norm(abs(g[:,:q].conj().T@f[:,:q])-np.eye(q))>1.e-8
    for t in range(3):
        power = np.linalg.matrix_power(u,t)
        check(power@f@x,power@g@x)
        for key,frame in [('isolated',g),('transfer',f)]:
            data = r[key][t]
            assert data['t']==t and data['B_retained']==q
            state = frame.conj().T@power@frame
            # Single input alternatives have unchanged B and pure A.
            cols = state[:,:q].reshape(q,q,q)
            amps = np.column_stack([cols[:,j,j] for j in range(q)])
            check(np.linalg.norm(amps,axis=0),np.ones(q))
            transfer = key=='transfer' and t==1
            check(abs(amps.conj().T@amps),np.eye(q) if transfer else np.ones((q,q)))
            if transfer:
                check(abs(amps),np.eye(q))
            check(data['response'],int(transfer))
            singular = np.linalg.svd((state@x).reshape(q,q),compute_uv=False)
            check(sum(singular**4),data['coherent_A_purity'])
            check(sum(singular**4),1/q if transfer else 1)
            check(np.linalg.norm(amps@amps.conj().T/q)**2,data['dephased_A_purity'])
            check(sum(abs((state@x).conj()@state[:,:q])**2)/q,data['global_overlap'])


def main():
    rows = json.loads((BASE/'intrinsic.json').read_text())
    assert len(rows)==24
    count = 0
    for i,(row,(tag,seed,u)) in enumerate(zip(rows,laws(),strict=True)):
        d = len(u)
        assert (row['D'],row['law'],row['seed'])==(d,tag,seed)
        assert (row['field']=='real')==np.isrealobj(u)
        assert len(row['lag'])==2*d
        if i%2:
            assert dict(rows[i-1],seed=seed)==row
        for t,entry in enumerate(row['lag'],1):
            check(bounds(np.linalg.matrix_power(u,t)),entry)
            count += 1
            if tag=='clock':
                check(entry,[1,1,1] if t%d==0 else [0,0,1])
            if tag=='identity':
                check(entry,[1,1,1])
            if tag=='involution':
                check(entry,[1,1,1] if t%2==0 else [0,(1-2/np.sqrt(d))**2,1])
        s = row['symmetry']
        assert s['path_power']==(2 if np.isrealobj(u) and np.linalg.det(u)<0 else 1)
        assert bool(s.get('swap'))==(tag=='clock' and d==4)
        if s.get('swap'):
            # Fourier projectors onto the real phases of a four-cycle.
            plus,minus = [sum(np.linalg.matrix_power(sgn*u,k) for k in range(4))/4
                          for sgn in (1,-1)]
            for p in (plus,minus):
                check(p@p,p)
                check(p.trace(),1)
            _,a = np.linalg.eigh(plus)
            _,b = np.linalg.eigh(minus)
            left,right = (a[:,-1]+b[:,-1])/np.sqrt(2),(a[:,-1]-b[:,-1])/np.sqrt(2)
            check(u@left,right)
            check(u@right,left)
            if np.isrealobj(u):
                assert s['preserved_under_signs']
            else:
                check(abs(np.vdot(left,(plus+1j*minus)@left))**2,s['alternative_overlap'])
        if tag=='involution':
            verify_record(u,row['records'])
    print('Verified 24 presentations,',count,'lag triples and six independent trajectory matches.')


if __name__=='__main__':
    main()
