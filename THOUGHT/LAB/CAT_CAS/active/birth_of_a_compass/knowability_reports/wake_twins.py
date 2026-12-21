"""Construct different plants with the same paid observations.

FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim
"""
from itertools import product
from fractions import Fraction as Q
from collections import Counter

from wake_check import acquire,move,mul,BOUNDS,independent


def null(rows,n):
    basis = []
    for row in rows:
        independent(row,basis)
    pivots = [next(j for j,v in enumerate(b) if v) for b in basis]
    w = [Q(0)]*n
    w[next(i for i in range(n) if i not in pivots)] = Q(1)
    for b,j in reversed(list(zip(basis,pivots))):
        w[j] = -mul(b,w)/b[j]
    assert any(w) and all(not mul(r,w) for r in rows)
    return w


def realize(p,r,initial,tape):
    # Output coordinates are the next d unloaded readings. Solve the
    # triangular impulse equations for the input column.
    d = len(p)
    a = [[int(j==i+1) for j in range(d)] for i in range(d-1)]+[p]
    c = [1]+[0]*(d-1)
    b = []
    for i in reversed(range(d)):
        b.append(r[i]+mul(p[i+1:],b))
    x = [z-mul(tape[:i],b[:i][::-1]) for i,z in enumerate(initial)]
    return a,b,c,x


def check(tape,left,right):
    paths = []
    for plant in (left,right):
        states,y = acquire(plant,tape)
        paths.append((states[-1],y))
    assert paths[0][1]==paths[1][1]
    d = len(left[0])
    for bit in (0,1):
        x,z = paths[0][0],paths[1][0]
        for t in range(2*d):
            x,u = move(left,x,bit if not t else 0)
            z,v = move(right,z,bit if not t else 0)
            if u!=v:
                return [bit,t+1,str(u),str(v)]
    raise AssertionError('no different future')


def fixed(tape,d):
    # R is a filter of width 2d annihilating all 2d-1 observed windows.
    assert len(tape)==4*d-2
    r = null([tape[i:i+2*d] for i in range(2*d-1)],2*d)
    b = [-z for z in r[:d]]
    c = [u-v for u,v in zip(b,r[d:])]
    initial = [mul(tape[i:i+d],r[d:]) for i in range(d)]
    left = realize([0]*d,b,initial,tape)
    right = realize([1]+[0]*(d-1),c,initial,tape)
    return list(map(str,r)),check(tape,left,right)


def adaptive(tape,d):
    assert len(tape)==3*d-2
    ys = [0]*d+tape[:len(tape)+1-d]
    v = null([ys[i:i+d]+tape[i:i+d] for i in range(2*d-1)],2*d)
    unit = [1]+[0]*(d-1)
    left = realize([0]*d,unit,[0]*d,tape)
    right = realize(v[:d],[1+v[d]]+v[d+1:],[0]*d,tape)
    assert acquire(left,tape)[1]==ys
    return list(map(str,v)),check(tape,left,right)


def census(earned):
    result = {}
    for d in BOUNDS:
        tape = earned[d]
        assert len(tape)==3*d-1
        checks = Counter()
        if d<=3:
            for u in product((0,1),repeat=4*d-2):
                _,(bit,delay,_,_) = fixed(list(u),d)
                checks[str(bit)+'/'+str(delay)] += 1
        result[str(d)] = dict(fixed=fixed(tape+[0]*(d-1),d),
                              adaptive=adaptive(tape[:-1],d),all_tapes=dict(checks))
    return result
