"""Evaluator side of the decision channel and blind transfer grading.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generating a measurement from whole-decision failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
import numpy as np


def closeness(x,y):
    return 255-np.abs(x+y-255)


def channel(flip):
    order = np.random.default_rng(86000).permutation(4)
    def grade(rows,pred):
        a,b,c,d = np.asarray(rows,dtype=np.int16)[:,order].T
        expected = closeness(a,b)>closeness(c,d)
        return ((expected==np.asarray(pred))^flip).astype(int).tolist()
    return grade


def cases(keys):
    for k in keys:
        for j in range(4):
            yield k,j,3+j%2+j//2,100*int(k.split('_')[1])+j


def teacher(k,j,x):
    s = 100*int(k.split('_')[1])+j
    a,b,c,*rest = x[:,np.random.default_rng(s+10000000).permutation(x.shape[1])].T
    u = closeness(a,b)
    v = closeness(c,rest[0]) if j%2 else closeness(b,c)
    if k.startswith('gain'):
        return np.maximum(u-v,0)
    if k.startswith('overlap'):
        return np.maximum(u+v-255,0)
    assert k.startswith('gap')
    return np.abs(u-v)
