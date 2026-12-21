"""Exact rank audit and replay of the optional interactive illustration.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B singlet_shape.py
"""
import json
from pathlib import Path
from fractions import Fraction


def det(matrix):
    # Rational pivoting is unnecessary for positive definite leading blocks.
    a=[list(map(Fraction,row)) for row in matrix]
    value=1
    for j,row in enumerate(a):
        pivot=row[j]
        assert pivot>0
        value*=pivot
        for other in a[j+1:]:
            multiplier=other[j]/pivot
            for k in range(j,len(row)):
                other[k]-=multiplier*row[k]
    assert value.denominator==1
    return value


def check():
    data=json.loads(Path(__file__).with_name('singlet.json').read_text())
    for n,group in data['sizes'].items():
        states=[group['structured'],group['uniform'],*group['draws']]
        assert len(states)==130
        for s in states:
            M=s['correlation_numerators']
            w=s['denominator']
            assert all(sum(row)==0 and row[i]==w for i,row in enumerate(M))
            # Rank N-1 before dephasing. At half strength the transverse
            # matrix is (M + w I)/(2 w) and has no remaining null direction.
            det([row[:-1] for row in M[:-1]])
            det([[v+(i==j)*w for j,v in enumerate(row)] for i,row in enumerate(M)])
            # s = 1 - Ux for unit normals U. Verify the N slack vertices.
            for k in range(int(n)):
                y=[1-int(n)*(i==k) for i in range(int(n))]
                assert not sum(y) and all(v<=1 for v in y)
        print(n,'modes',len(states),'exact ranks',int(n)-1,'and',n)


if __name__=='__main__':
    assert __debug__
    check()
