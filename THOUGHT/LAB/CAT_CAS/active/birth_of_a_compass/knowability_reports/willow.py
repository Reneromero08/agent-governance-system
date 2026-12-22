"""Induce a local communication program by simulating directed interventions.

FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_willow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import defaultdict
from itertools import product
from hashlib import sha256
import numpy as np


ARMS = ('live','restricted','uniform','ordinal','binary','pulse','sparse',
        'alternate','second','half','wait1','wait2','deadline')
SPARSE = sorted(range(256), key=lambda n:(n.bit_count(),n))


def programs(records, restricted):
    # records is a list of ordered port lists, no endpoint addresses.
    rows = [(parent,j,*triple) for parent,block in enumerate(records)
            for j,triple in enumerate(block)]
    a = np.asarray(rows,dtype=np.int64)
    n = len(rows)
    yield [0], np.zeros(n,dtype=np.int64)
    yield [1], np.ones(n,dtype=np.int64)
    if n<2:
        return
    pairs = []
    base = 0
    for block in records:
        for i in range(base,base+len(block)):
            for j in range(base,base+len(block)):
                if i!=j:
                    pairs.append((i,j))
        base += len(block)
    left,right = np.asarray(pairs,dtype=np.int64).reshape(-1,2).T
    yes = np.ones(len(left),dtype=bool)
    selectors = [[yes,a[left,1]>a[right,1],a[left,1]<a[right,1]]]
    for k in range(2,5):
        eq = a[left,k]==a[right,k]
        selectors.append([yes,eq,~eq])
    for rule in product(range(3),range(3),range(3),range(1 if restricted else 3)):
        active = yes.copy()
        for flags,i in zip(selectors,rule):
            active &= flags[i]
        count = np.bincount(left[active],minlength=n)
        for k in range(17):
            bits = (count==k) if k<8 else ((count>0) if k==8 else ((count>>(k-9))&1))
            yield [*rule,k],bits.astype(np.int64,copy=False)


def induce(records, ordinary, restricted, last):
    # The virtual bench provides the receiver's ordinary class for each
    # port, in the same order as the ports. Classes are file-local.
    idx = {}
    base = 2*np.array([idx.setdefault(q,len(idx)) for q in ordinary],dtype=np.int64)
    count = len(base)
    weight = [0,0]+[(9 if last else 2+(i-1).bit_length())*i for i in range(2,count+1)]
    fees = np.asarray(weight,dtype=np.int64)
    best = None
    trials = 0
    digest = sha256()
    for code,bits in programs(records,restricted):
        hist = np.bincount(base+bits)
        score = int(fees[hist].sum()+bits.sum())
        digest.update(score.to_bytes(8,'little'))
        trials += 1
        if best is None or score<best[0]:
            best = score,code
    return dict(rule=best[1],loss=best[0],trials=trials,fitness=digest.hexdigest())


def emit(code,block):
    if len(code)==1:
        return [code[0]]*len(block)
    side,*conds,test = code
    out = []
    for i,item in enumerate(block):
        n = 0
        for j,other in enumerate(block):
            if i==j or (side==1 and j>i) or (side==2 and j<i):
                continue
            if all(k==0 or ((x==y)==(k==1)) for k,x,y in zip(conds,item,other)):
                n += 1
        out.append(int(n==test) if test<8 else (int(n>0) if test==8 else (n>>(test-9))&1))
    return out


def direct(arm,block,t):
    if arm=='uniform':
        return [0]*len(block)
    if arm=='ordinal':
        return [(j>>t)&1 for j in range(len(block))]
    groups = defaultdict(list)
    initial = arm in ('binary','pulse','sparse')
    for j,fields in enumerate(block):
        groups[fields[0 if initial else 1]].append(j)
    out = [0]*len(block)
    for indexes in groups.values():
        n = len(indexes)
        for k,i in enumerate(indexes):
            if arm=='binary':
                flag = (k>>t)&1
            elif arm=='pulse':
                flag = k==t+1
            elif arm=='sparse':
                flag = (SPARSE[k%256]>>t)&1
            elif arm=='second':
                flag = k==1
            elif arm=='half':
                flag = k>=n-n//2
            elif arm=='deadline':
                room = 1<<(7-t)
                ones = n//2 if n>2*room else max(0,n-room)
                flag = k>=n-ones
            else:
                delay = {'alternate':0,'wait1':1,'wait2':2}[arm]
                flag = t>=delay and k%2==1
            out[i] = int(flag)
    return out
