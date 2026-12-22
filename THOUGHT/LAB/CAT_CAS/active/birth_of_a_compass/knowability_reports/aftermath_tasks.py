"""One-row access at selection time and separate grading after sealing.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_aftermath.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce a measurement strategy from the cost of earlier decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import numpy as np
from byte_examples import grid,images,tests
from byte_induction import run


def menu(k):
    rng = np.random.default_rng(int(k.split('_')[1]))
    return np.vstack((grid(5),rng.integers(1,255,(96,5),dtype=np.int16)))


def target(k,j):
    name,f = k.split('_')
    cols = np.random.default_rng(100*int(f)+j).permutation(5)
    def op(i,a,b):
        digit = (j//(3**i))%3
        if digit==0:
            return np.maximum(a-b,0)
        if digit==1:
            return 255-np.abs(a+b-255)
        return np.abs(a-b)
    def read(x):
        a,b,c,d,e = x[:,cols].T
        p,q = op(0,b,c),op(1,d,e)
        if name=='canopy':
            return op(3,op(2,a,p),q)
        assert name=='terrace'
        return op(3,a,op(2,p,q))
    return read


def observe(pupil,k,j,rule,x):
    fn = target(k,j)
    paid = []
    def read(q):
        assert 0<=q<128 and len(paid)<8
        y = int(fn(x[q:q+1])[0])
        paid.append([q,y])
        return 255-y if rule=='rename' else y
    item = pupil.learn(read,'live' if rule=='rename' else rule)
    if rule=='rename':
        for event in item['trace']:
            event[1] = 255-event[1]
    assert [v[:2] for v in item['trace']]==paid
    return item


def grade(k,rows,answers):
    files = images()
    for j,row in enumerate(rows):
        errors = {t['answer']:[] for t in row.values() if t['answer'] is not None}
        fn = target(k,j)
        seed = int(k.split('_')[1])*100+j
        for _,batch in [('corners',grid(5)),*tests(5,seed,files)]:
            for a in errors:
                errors[a].append(0)
            for start in range(0,len(batch),65536):
                x = batch[start:start+65536].astype(np.int16)
                y = fn(x)
                for a in errors:
                    p = answers[str(a)]
                    errors[a][-1] += int(np.count_nonzero(run(p,x.T)!=y))
        for t in row.values():
            a = t['answer']
            t['errors'] = errors.get(a)
            t['credit'] = 9-len(t['trace']) if a is not None and not any(errors[a]) else 0
