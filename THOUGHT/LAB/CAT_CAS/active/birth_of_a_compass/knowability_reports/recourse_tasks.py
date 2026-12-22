"""Fresh transfer interface using the 043 catalog and read budget.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_recourse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover and reuse certified substitutions of the observer's own experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import numpy as np
from aftermath_tasks import menu,grid,images,tests,run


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
        if name=='ladder':
            return op(3,op(2,op(1,op(0,a,b),c),d),e)
        assert name=='spire'
        return op(3,a,op(2,b,op(1,c,op(0,d,e))))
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
