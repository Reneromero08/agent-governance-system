"""Anonymous transfer grader for a new five-variable composition.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_relevance.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize contextual measurements after a failed scalar search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import numpy as np
from byte_examples import grid,images,tests
from byte_induction import run,interpolate


def panels(keys):
    for k in keys:
        for j in range(16):
            yield k,j,100*int(k.split('_')[1])+j


def target(k,j,s,x):
    a,b,c,d,e = x[:,np.random.default_rng(s+10000000).permutation(5)].T
    def op(i,u,v):
        if not j&(1<<i):
            return np.maximum(0,u-v)
        return 255-np.abs(u+v-255) if k.startswith('exposure') else np.abs(u-v)
    return op(3,a,op(2,op(1,b,op(0,c,d)),e))


def grade(tasks):
    files = images()
    for k,j,s in panels(tasks):
        row = tasks[k][j]
        codes = {r['code'] for r in row['ops'].values() if r['code']}
        errors = {p:[] for p in codes}
        lengths,analytic = [],[]
        for name,batch in [('corners',grid(5)),*tests(5,s,files)]:
            lengths.append([name,len(batch)])
            analytic.append(0)
            for p in codes:
                errors[p].append(0)
            for start in range(0,len(batch),65536):
                x = batch[start:start+65536].astype(np.int16)
                y = target(k,j,s,x)
                ext = interpolate(x,np.array(row['corner']))
                analytic[-1] += int(np.count_nonzero(ext!=255*y.astype(np.int64)))
                for p in codes:
                    errors[p][-1] += int(np.count_nonzero(run(p,x.T)!=y))
        row.update(errors=errors,analytic=analytic,lengths=lengths)
        row['hits'] = [a for a,r in row['ops'].items() if r['code'] and not any(errors[r['code']])]
