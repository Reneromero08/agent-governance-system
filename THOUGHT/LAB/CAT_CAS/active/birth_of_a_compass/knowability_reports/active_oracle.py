"""A charged point interface and a separate external grader.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import numpy as np

from byte_examples import grid,images,tests
from byte_induction import run


def teacher(key,j):
    name,f = key.split('_')
    seed = int(f)*100+j
    cols = np.random.default_rng(seed).permutation(5)
    def op(i,u,v):
        index = (j//3**i)%3
        if index==0:
            return np.maximum(0,u-v)
        if index==1:
            return 255-np.abs(u+v-255)
        return np.abs(u-v)
    def fwd(x):
        a,b,c,d,e = x[:,cols].T
        p = op(0,a,b)
        if name=='fork':
            return op(3,op(2,p,op(1,c,d)),e)
        assert name=='elbow'
        return op(3,p,op(2,c,op(1,d,e)))
    return fwd


def observe(observer,menu,key,j,rule,path=()):
    oracle = teacher(key,j)
    paid = []
    def read(q):
        assert 0<=q<len(menu) and len(paid)<8
        y = int(oracle(menu[q:q+1])[0])
        paid.append([q,y])
        return 255-y if rule=='rename' else y
    item = observer.learn(read,'live' if rule=='rename' else rule,path)
    if rule=='rename':
        for event in item['trace']:
            event[1] = 255-event[1]
    assert [t[:2] for t in item['trace']]==paid
    return item


def grade(trials,groups):
    files = images()
    for key,rows in trials.items():
        for j,row in enumerate(rows):
            fn = teacher(key,j)
            seed = 100*int(key.split('_')[1])+j
            answers = {t['answer'] for t in row.values()}-{None}
            errors = {a:[] for a in answers}
            for _,batch in [('corners',grid(5)),*tests(5,seed,files)]:
                for a in answers:
                    errors[a].append(0)
                for start in range(0,len(batch),65536):
                    x = batch[start:start+65536].astype(np.int16)
                    y = fn(x)
                    for a in answers:
                        errors[a][-1] += int(np.count_nonzero(run(groups[a][0],x.T)!=y))
            for t in row.values():
                a = t['answer']
                t['errors'] = errors.get(a)
                t['credit'] = 9-len(t['trace']) if a is not None and not any(errors[a]) else 0
