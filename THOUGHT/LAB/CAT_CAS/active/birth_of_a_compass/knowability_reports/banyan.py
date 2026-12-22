"""Discover a contraction and compile a new experiment from the old observations.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_banyan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile an obstruction into a new experiment and bound necessary adaptive depth
BRANCH_STATUS: OPEN
OFF_MOONSHOT: operator theory and finite projection checks only, no language or hardware claim
"""
from fractions import Fraction as F
from itertools import product
import base64
import json
import zlib
import numpy as np
from numpy.linalg import norm

from audit_thimble import ROOT, digest, open_record, pack, acquire, learn, execute

CALLS = '2864d2f7382794e51d71581c8a65be1f5f2d7308607cb25917b4206337e4a6c3'
EARLY = '9a89dc728dceccb8fd2aab591e7a4dd7dfd46b57562021f2658578e189101563'
KINDS = list(product(range(-2,3),(0,1)))+[(0,2)]


def feature(kind,x):
    shift,rev = kind
    if rev==2:
        return np.broadcast_to(x.sum(axis=-1,keepdims=True),x.shape)
    return np.roll(x[...,::-1] if rev else x,shift,axis=-1)


def fit(rows,bad=False,offset=0):
    # Cross every pull with every push on that same station.
    rules = list(product(range(len(KINDS)),range(len(KINDS)),(1,-1)))
    cuts = []
    for k,r in enumerate(rows):
        v,w,x,y = [np.array([a[key] for a in r]) for key in ('v','w','x','y')]
        if bad:
            x = np.roll(x,1,axis=0)
        y = np.roll(y,offset,axis=1)
        left = [v@feature(kind,y).T for kind in KINDS]
        right = [w@feature(kind,x).T for kind in KINDS]
        old = len(rules)
        rules = [(a,b,s) for a,b,s in rules if abs(left[a]-s*right[b]).max()<=1e-9]
        if len(rules)<old:
            cuts.append([k,len(rules)])
    return dict(rules=rules,cuts=cuts)


def induce():
    raw = (ROOT/'sorrel_calls.jsonl').read_bytes()
    assert digest(raw)==CALLS
    rows = []
    for line in raw.splitlines():
        row = json.loads(line)
        data = zlib.decompress(base64.b64decode(row['zlib64']))
        assert row['sha']==digest(data)
        rows.append(json.loads(data)['arms']['live'])
    assert len(rows)==64 and all(len(z)==6 for z in rows)
    facts = [fit(rows),fit(rows,bad=True),fit(rows,offset=1)]
    assert [len(f['rules']) for f in facts]==[1,0,1]
    assert facts[0]['rules']!=facts[2]['rules']
    old = open_record((ROOT/'thimble.holo').read_bytes(),EARLY,'compass.thimble.v1')
    _,memory,live = acquire()
    rebuild = learn(memory,live,False,True)
    assert pack(rebuild)==pack(old['full'])
    return json.loads(pack(dict(facts=facts,prior=EARLY,archive=CALLS,program=rebuild['winner'])))


def eliminate(program,h,rhs,exact):
    n = len(h)
    t = np.column_stack((h,rhs))
    if exact:
        rows = np.array(execute(program,t.tolist()))
        assert np.array_equal(rows[:,:n],np.eye(n,dtype=int))
        return rows[:,-1]
    mask,(f,m),(g,u,v),(l,p,q) = program
    for j in range(n):
        i = j+int(np.argmax(abs(t[j:,j])))
        t[[i,j]] = t[[j,i]]
        anchor = t[j].copy()
        a = anchor[j]
        assert a!=0
        t[j] = f*(a**m)*anchor
        for i in range(n):
            b = t[i,j]
            if i!=j and b and mask & (2 if i<j else 1):
                t[i] = g*a**u*b**v*t[i]+l*a**p*b**q*anchor
    return t[:,-1]


def residual(rule,target,Y,exact):
    if not len(Y):
        return target.copy(),None
    a,b,sign = rule['facts'][0]['rules'][0]
    # A transformed old reply must annihilate the new question.
    # For a nontrivial edit-side transform we would need extra pushes.
    assert KINDS[b]==(0,0)
    M = feature(KINDS[a],np.array(Y))*sign
    coeff = eliminate(rule['program'],M@M.T,M@target,exact)
    return target-M.T@coeff,coeff


def operate(rule,target,pull,push,exact=False):
    d = len(target)
    X,Y,records = [],[],[]
    for j in range(d+1):
        r,z = residual(rule,target,Y,exact)
        closed = not np.any(r) if exact else norm(r)<1e-9
        if closed:
            return np.array(X).T@z,records
        if j==d:
            raise ArithmeticError('full space still unresolved')
        v = r/(r@target)
        w = pull(v)
        x = w.copy()
        if not exact:
            for _ in range(2):
                for old in X:
                    x -= old*(old@x)
            assert norm(x)>1e-14
            x /= norm(x)
        y = push(x)
        records.append(dict(v=v,w=w,x=x,y=y))
        X.append(x)
        Y.append(y)
    raise AssertionError('unreachable')
