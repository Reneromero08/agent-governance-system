"""Rehearsal generation and separate external grading for failure repair.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_repair_team.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn directed rescue from prior execution failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import json
from random import Random
import numpy as np
from byte_examples import ROOT,grid,random_rows,images,tests
from byte_induction import BASE,run,interpolate
from archive_beam import solve


def libraries():
    h, = json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']
    return [h,json.loads((ROOT/'bytecode_library.json').read_bytes())['live']['macros'][2]]


def draw(rng,n):
    if n==0:
        return rng.choice('abcd1')
    op = rng.randrange(2)
    left = rng.randrange(n)
    return [op,draw(rng,left),draw(rng,n-left-1)]


def symbols(tree):
    if isinstance(tree,str):
        return {tree}
    return {tree[0]} | symbols(tree[1]) | symbols(tree[2])


def teacher(tree,x,lib):
    if isinstance(tree,str):
        return run(tree,x.T),0
    op,l,r = tree
    a,u = teacher(l,x,lib)
    b,v = teacher(r,x,lib)
    return run(lib[op],(a,b)),u+v+lib[op].count('-')


def rehearse(rules):
    rows = []
    screen = grid(4,(0,1,127,254,255))
    counts = dict(screen=0,targets=0,blind=0,fit=0,calls=0,peak=0,nodes=0)
    for seed,macro in zip((100031,100032),libraries(),strict=True):
        rng,seen = Random(seed),set()
        for attempt in range(1,4097):
            tree = draw(rng,rng.randint(3,5))
            used = symbols(tree)
            if len(used & set('abcd'))<3 or not {0,1} <= used:
                continue
            expected,n = teacher(tree,screen,[BASE,macro])
            counts['screen'] += n
            if len(np.unique(expected))<5 or expected.tobytes() in seen:
                continue
            s = 100*seed+len(seen)
            seen.add(expected.tobytes())
            x = np.vstack((grid(4),random_rows(4,128,s)))
            test = np.vstack((screen,random_rows(4,1024,s+50000000)))
            y,m = teacher(tree,x,[BASE,macro])
            truth,p = teacher(tree,test,[BASE,macro])
            counts['targets'] += m+p
            ops,hits = [],[]
            for i,rule in enumerate(rules):
                r = solve(x,y,[rule],macro)
                code = r['code']
                counts['fit'] += r['cost']
                counts['calls'] += r['calls']
                counts['peak'] = max(counts['peak'],r['peak'])
                counts['nodes'] = max(counts['nodes'],(code or '').count('-'))
                if code:
                    counts['blind'] += code.count('-')
                    if np.array_equal(run(code,test.T),truth):
                        hits.append(i)
                ops.append(r)
            rows.append(dict(seed=s,tree=tree,ops=ops,hits=hits,attempt=attempt))
            if len(seen)%8==0:
                print('rehearsed',len(rows),flush=True)
            if len(seen)==32:
                break
        assert len(seen)==32
    return dict(rows=rows,counts=counts)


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
    return op(3,op(2,op(0,a,b),op(1,c,d)),e)


def grade(tasks):
    files = images()
    for k,j,s in panels(tasks):
        row = tasks[k][j]
        codes = {r['code'] for r in row['ops'] if r['code']}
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
        row['hits'] = [a for a,r in enumerate(row['ops']) if r['code'] and not any(errors[r['code']])]
