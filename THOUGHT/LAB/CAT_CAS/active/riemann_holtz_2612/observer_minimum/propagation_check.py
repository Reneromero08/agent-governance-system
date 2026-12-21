"""Full four-mode density matrices from Pauli operators, without sector reduction.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B propagation.py --verify
"""
import numpy as np
from singlet_check import X,Y,Z,I


def local(a,k):
    return np.kron(np.eye(2**(3-k)),np.kron(a,np.eye(2**k)))


def independent(data):
    q=data['sizes']['4']['cases'][-1]
    sites=np.array([[local(a,k) for a in (X,Y,Z)] for k in range(4)])
    J=sites.sum(axis=0)/2
    H=sum(v@v for v in J)/2
    extra=sum(s@v for s,v in zip(sites[0],J))/2
    psi=np.zeros(16,complex)
    w=(-1+np.sqrt(3)*1j)/2
    psi[[3,5,6,9,10,12]]=np.array([1,w,w*w,w*w,w,1])/np.sqrt(6)
    rho=np.outer(psi,psi.conj())
    D=np.diag(np.diag(rho))
    obs=sites[:,2]
    recorded=[]
    for kind,initial,law in [('phase',rho,H),('reset',rho,H),('reset',D,H),
                             ('phase',rho,H+extra),('phase',rho.conj(),H+extra),
                             ('phase',D,H+extra)]:
        delta=np.zeros_like(rho)
        for new,b in enumerate([1,-1]):
            if kind=='phase':
                G=(np.eye(16)+1j*b*obs[1])/np.sqrt(2)
                delta+=b*(G@initial@G.conj().T)/2
            else:
                for old in [0,1]:
                    R=local(np.outer(I[new],I[old]),1)
                    delta+=b*(R@initial@R.T)/2
        e,V=np.linalg.eigh(law)
        result=[]
        for t in [0,np.pi/6,np.pi/2,np.pi]:
            U=(V*np.exp(-1j*e*t))@V.conj().T
            out=U@delta@U.conj().T
            result.append([np.trace(out@z).real for z in obs])
        recorded.append(result)
    assert np.max(abs(np.array(recorded[:-1])-q['measured_example']))<1e-9
    assert np.max(np.abs(recorded[-1]))<1e-9
    print('Four-mode direct Pauli and density checks passed')
