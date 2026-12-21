"""After the frozen study. Count additional linear moments for one fixed route.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B orientation_rank.py
"""
import json
from fractions import Fraction
from itertools import combinations,permutations
from pathlib import Path
import numpy as np
from orientation_model import marginal,check,collisions
from orientation_local import templates,observables,moments,X,Y,Z,I


def integer_powers():
    # Exact Gaussian integers in a safe range. On a rank-one spin tensor
    # the scalar Casimir part of L acts as the identity. Compute (8 L)^r.
    import sympy as sp
    eye=sp.eye(2)
    axes=(sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-sp.I],[sp.I,0]]),sp.diag(1,-1))
    kron=sp.kronecker_product
    spins=[(kron(a,eye,eye),kron(eye,a,eye),kron(eye,eye,a)) for a in axes]
    op=spins[2][2]
    rows=[]
    # In each pairing the partner of the final Z must itself carry Z.
    contractions=[]
    for k in (2,1,0):
        contractions.append(sum((kron(*[axes[2] if j==k else a for j in range(3)])
                                 for a in axes),sp.zeros(8)))
    for degree in range(1,6):
        nxt=8*op
        for a,b,i in spins:
            J=a+b+i
            nxt+=(2*a+b)*(J*op-op*J)
        op=nxt.expand()
        weights=[sp.simplify(sp.trace(op*q)/8) for q in contractions]
        assert all(v.is_Integer for v in weights)
        if degree%2:
            rows.append([Fraction(int(x)*(-1)**(degree//2),8**degree) for x in weights])
    for row in rows:
        assert row[1]==row[2]
    assert rows[0]==[0,0,0]
    det=rows[1][0]*rows[2][1]-rows[1][1]*rows[2][0]
    assert det!=0
    print('Exact derivatives',rows,'minor',det)
    return rows


def independent_directions():
    # Four sites per block. Pick sites 0 and 2 of each. The transition
    # between the two singlets vanishes on either site individually.
    s=np.array([0,1,-1,0])/np.sqrt(2)
    t=np.array([0,1,1,0])/np.sqrt(2)
    u=np.kron(s,s)
    v=(np.eye(16)[3]+np.eye(16)[12]-np.kron(t,t))/np.sqrt(3)
    check(u@v,0)
    check(v@v,1)
    for axis in (X,Y,Z):
        spin=sum(np.kron(np.kron(np.eye(1<<k),axis),np.eye(1<<(3-k))) for k in range(4))
        check(spin@u,0)
        check(spin@v,0)
    base=np.array([(np.kron(u,u)+sign*np.kron(v,v))/np.sqrt(2) for sign in (1,-1)])
    # Permute the states so a,b,i,j occupy fixed sites 0,1,2,3.
    words=np.arange(256)
    deltas=[]
    for order in [[0,2,4,6],[0,4,2,6],[0,4,6,2]]:
        order=order+[1,3,5,7]
        old=sum(((words>>new)&1)<<previous for new,previous in enumerate(order))
        pair=base[:,old]
        for k in (1,2,3):
            for sites in combinations(range(8),k):
                rho=marginal(pair,8,sites)
                check(rho[0],rho[1])
        values,_,h=moments(marginal(pair,8,[0,1,2,3]),4)
        deltas.append(values[0,h:]-values[1,h:])
    check(np.array(deltas),np.eye(3)*2/3)
    print('Independent quartet differences',np.round(deltas,6))


def minimal():
    integer_powers()
    independent_directions()
    data=json.loads(Path(__file__).with_name('orientation.json').read_text())
    primary=data['matched']['6'][3]['example']
    changes=np.subtract(*primary['quartets'])
    check(changes,np.sqrt(8)/5*np.array([1,0,-1]))
    # Six modes. The product of all six Zs is -1. The all-Z quartet
    # is fixed by the remaining pair. Check every ordered quartet.
    for _,pair in collisions(6):
        for quartet in permutations(range(6),4):
            rest=sorted(set(range(6))-set(quartet))
            two,_,_=moments(marginal(pair,6,rest),2)
            values,_,h=moments(marginal(pair,6,quartet),4)
            check(values[:,h:].sum(axis=1),-two[:,1])
    # Cross-check the two-column formula on the primary routing reversal.
    weights=np.einsum('tij,kji->tk',observables(4,2,3,.5),templates(4)[1]).real[:,-3:]
    check(weights[:,1],weights[:,2])
    expected=(weights[:,0]-weights[:,1])*changes[0]
    measured=np.subtract(primary['plus'],primary['minus'])[:,primary['receiver']]
    check(measured,expected)
    print('Signal gaps at the six times',np.round(measured,8))


if __name__=='__main__':
    assert __debug__
    minimal()
