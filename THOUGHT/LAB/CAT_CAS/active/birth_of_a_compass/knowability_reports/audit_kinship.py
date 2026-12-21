"""Withhold all labels and jobs until acquisition. Replay every intervention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kinship.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering shorter sensors and revising relational constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim
"""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter,process_time

from audit_rotor import Tape,truth
from kinship import Student
from rotor import Compiler,learn,reduce_fixed
from rotor_proof import atlas


def world(i):
    rng = Random(962400+i)
    parts = ([(1,2)] if i == 0 else [(2,3)] if i == 1 else
             [(3+(i-2)//3,2)] if i < 11 else [(0,4),(1,5),(2,3),(3,2)])
    tagged = []
    for j,(depth,k) in enumerate(parts):
        prefix = (j//2,j%2) if len(parts)>1 else ()
        for h in range(depth+1):
            for path in product(range(2),repeat=h):
                for c in (range(k) if h==depth else [-1]):
                    tagged.append((j,(prefix+path,c)))
    rng.shuffle(tagged)
    groups = [([a for a,(p,_) in enumerate(tagged) if p==j],k)
              for j,(_,k) in enumerate(parts)]
    return rng,[x for _,x in tagged],groups


class Meter:
    def __init__(self,labels):
        self.tape = Tape(labels)
        self.cache = {}

    def __call__(self,w):
        if w not in self.cache:
            self.cache[w] = self.tape.measure(w)
        else:
            self.tape.work['cached'] += 1
        return self.cache[w]

    def bill(self):
        w = self.tape.work
        assert w['pulses']==2*w['forward'] and w['restores']==w['reads']==len(self.cache)
        return dict(w)


def direct(ids,k,read):
    if k == 2:
        return atlas(ids,read)[0]

    def top(seq):
        a = seq[0]
        for b in seq[1:]:
            if read((a,b,a))==3:
                a = b
        return a

    def split(seq):
        if len(seq) == k:
            return seq
        a = top(seq)
        other = [b for b in seq if b!=a]
        u = top(other)
        left = [b for b in other if b==u or read((b,u,b))==3]
        return a,split(left),split([b for b in other if b not in left])

    def align(a,l,r,p):
        if isinstance(l,list):
            remaining = list(r)
            for x in l:
                y = next((z for z in remaining[:-1] if read((x,a,z))==1),remaining[-1])
                p[x] = y
                remaining.remove(y)
        else:
            x,m,n = l
            y,u,v = r
            p[x] = y
            if not any(read((m[0],a,b))==1 for b in (u if isinstance(u,list) else [u[0]])):
                u,v = v,u
            align(a,m,u,p)
            align(a,n,v,p)

    def descend(tree):
        if isinstance(tree,list):
            return {}
        a,l,r = tree
        p = {}
        align(a,l,r,p)
        left = descend(l)
        return (left | {(p[b],p[c]):p[d] for (b,c),d in left.items()}
                | {(a,b):c for b,c in p.items()} | {(a,c):b for b,c in p.items()})

    return descend(split(ids))


def score(table,oracle,meter,trace):
    result = dict(bill=meter.bill(),trace=trace)
    result['errors'] = (sum(table.get(key,'missing')!=val for key,val in oracle.items())
                        if table is not None else None)
    return result


def acquire(student,i,labels,groups):
    n = len(labels)
    assert n<=95
    meter = Meter(labels)
    before = deepcopy(student)
    table,trace = student.acquire(n,meter)
    oracle = truth(labels)
    records = {'live':score(table,oracle,meter,trace)}
    if i >= 1:
        for mode in (('frozen',) if i==1 else
                     ('no_triangles','plain','no_covariance','old_name')):
            meter = Meter(labels)
            out,info = before.acquire(n,meter,mode,allow=False)
            records[mode] = score(out,oracle,meter,info)

    meter = Meter(labels)
    old,work = learn(n,meter)
    records['old'] = score(old,oracle,meter,dict(work))
    meter = Meter(labels)
    sparse = {}
    for ids,k in groups:
        sparse.update(direct(ids,k,meter))
    changed = {key:c for key,c in oracle.items() if c is not None and c!=key[1]}
    # The recursive comparator is charged for identifying the whole shape
    # and orienting its branches, as in rotor_proof.
    records['direct'] = dict(bill=meter.bill(),changed=len(sparse),errors=int(changed!=sparse))
    return records,table


def jobs(rng,labels,table):
    n = len(labels)
    t = Tape(labels)
    def draw(k):
        return tuple(rng.randrange(n) for _ in range(k))
    compiler = Compiler(table,n) if table is not None else None
    results = {}
    for kind,size,reps in [('uniform',4096,1),('repeat',37,128)]:
        w = draw(size)*reps
        bg = draw(103)
        target = t.effect(bg+w)
        bits,stacks = t.effect(w)
        minimum = len(bits)+sum(len(s) for _,s in stacks)
        adj,checks = reduce_fixed(w)
        assert t.effect(bg+adj) == target
        row = dict(raw=len(w),literal=len(adj),comparisons=checks,minimum=minimum)
        if compiler:
            prediction,work = compiler.run(w)
            correct = t.effect(bg+prediction)==target and len(prediction)==minimum
            row.update(output=len(prediction),work=work,correct=correct)
        results[kind] = row
    return results,t.work


def stream():
    student = Student()
    for i in range(14):
        rng,labels,groups = world(i)
        scores,table = acquire(student,i,labels,groups)
        outcomes,verify = jobs(rng,labels,table if scores['live']['errors']==0 else None)
        yield dict(device=i,n=len(labels),scores=scores,jobs=outcomes,verify=verify,
                   lessons=student.lessons)


def main(mode):
    assert mode in ('record','check') and __debug__
    path = Path(__file__).with_name('kinship_stream.jsonl')
    old = path.read_bytes().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    for i,row in enumerate(stream()):
        data = (json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
        if i<len(old):
            assert old[i] == data
        else:
            assert mode=='record'
            with path.open('ab') as f:
                f.write(data)
        print(i,row['n'],row['lessons'],[(m,s['errors'],s['bill'].get('pulses',0))
              for m,s in row['scores'].items()],flush=True)
    assert len(old)<=i+1==14
    print(mode,'wall',perf_counter()-start,'cpu',process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
