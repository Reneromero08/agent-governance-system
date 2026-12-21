"""Check the primary reversal with full Pauli Hamiltonians in 64 dimensions.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B orientation_check.py
"""
from pathlib import Path
import json
from functools import reduce
from itertools import combinations
import numpy as np
from singlet_check import X,Y,Z,I
from orientation_model import collisions,TIMES,check


def direct():
    # Original labels A C are marked, B sends. No relabeling in evolution.
    spins=np.array([[reduce(np.kron,[axis if q==r else I for q in reversed(range(6))])
                     for axis in (X,Y,Z)] for r in range(6)])
    J=spins.sum(axis=0)/2
    H=sum(v@v for v in J)/2
    first=H+sum(s@v for s,v in zip(spins[0],J))/2
    second=first+sum(s@v for s,v in zip(spins[2],J))/4
    example=json.loads(Path(__file__).with_name('orientation.json').read_text())['matched']['6'][3]['example']
    assert example['order']==[0,2,1,3,4,5] and example['sender']==2
    pair=list(collisions(6))[3][1]
    for q in pair:
        check(J@q,0)
    for a,b in combinations(range(6),2):
        check(np.array([np.vdot(q,spins[a,2]@spins[b,2]@q) for q in pair]),-.2)
    A=spins[0,0]@spins[2,0]@spins[1,2]@spins[5,2]
    check(np.array([np.vdot(q,A@q) for q in pair]),(.2+np.array([1,-1])*np.sqrt(2)/5))
    for count,law in enumerate([first,second]):
        e,V=np.linalg.eigh(law)
        for j,psi in enumerate(pair):
            target=example[['plus','minus'][j] if count else 'one']
            rho=np.outer(psi,psi.conj())
            delta=1j*(spins[1,2]@rho-rho@spins[1,2])/2
            for m,t in enumerate(TIMES):
                U=(V*np.exp(-1j*t*e))@V.conj().T
                out=U@delta@U.conj().T
                check(np.einsum('ij,kji->k',out,spins[example['order'],2]),target[m])
    print('Primary response verified from 64-dimensional density matrices')


if __name__=='__main__':
    assert __debug__
    direct()
