"""Evaluator for two families of anonymous five-channel byte transformations.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_archive.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve complementary heuristics and recombine surviving computations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import numpy as np
from byte_examples import grid,random_rows,images,tests
from byte_induction import run,interpolate
from archive_beam import expand


def panels(keys):
    for key in keys:
        for label in range(16):
            seed = 100*int(key.split('_')[1])+label
            yield key,label,seed


def target(key,label,seed,x):
    a,b,c,d,e = x[:,np.random.default_rng(seed+10000000).permutation(5)].T
    def combine(i,u,v):
        return 255-abs(u+v-255) if label>>i & 1 else np.maximum(u-v,0)
    left = combine(1,combine(0,a,b),c)
    if key.startswith('fork'):
        return combine(3,left,combine(2,d,e))
    return combine(3,combine(2,left,d),e)


def cross_trace(tree,x,y,lib):
    # Test each occurrence of each mixed pair in the returned derivation.
    rows = []
    def walk(t,path):
        if isinstance(t,str):
            return
        _,op,a,b = t
        if type(a)==list and type(b)==list and not (a[0]&b[0]):
            changes = []
            for side in (2,3):
                counts = []
                for leaf in '01':
                    patched = replace(tree,path+[side],leaf)
                    counts.append(int(np.count_nonzero(run(expand(patched,lib),x.T)!=y)))
                changes.append(counts)
            rare = any((node[0]&9)==0 for node in (a,b))
            rows.append(dict(path=path,masks=[a[0],b[0]],changes=changes,
                             qualifies=rare and all(max(c)>0 for c in changes)))
        walk(a,path+[2])
        walk(b,path+[3])

    def replace(t,path,leaf):
        if not path:
            return leaf
        copy = t.copy()
        copy[path[0]] = replace(copy[path[0]],path[1:],leaf)
        return copy
    if tree:
        walk(tree,[])
    return rows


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
        if not any(analytic):
            row['hits'].append('analytic')
