"""Hidden drifting stacks, independent calibration checks and deployment costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_weave.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, lifting learned experiments into reusable verification programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: changing partitions of reversible stacks, no hardware claim
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter,process_time

from audit_kinship import Meter,Student,world
from audit_rotor import Tape
from kinship_proof import audit_words,labels_for,height,partitions
from rotor import Compiler,reduce_fixed
from weave import Learner,Library,canonical,emit,predict


def seed():
    _,labels,_ = world(0)
    m = Meter(labels)
    student = Student()
    _,trace = student.acquire(len(labels),m)
    return Library(student.pair),dict(bill=m.bill(),trace=trace)


class Lab:
    def __init__(self,actual):
        self.tape = Tape(labels_for(actual))
        self.n = len(actual)
        self.work = self.tape.work

    def __call__(self,w):
        assert 0<len(w)<=2*self.n
        self.work['longest'] = max(self.work['longest'],len(w))
        h = height(self.tape,w)
        self.work['reads'] += 1
        assert self.work['reads']<=4*self.n*self.n
        return h


def panel(n,rng):
    order = list(range(n))
    rng.shuffle(order)
    separate = tuple(range(n))
    joined = (0,)*n
    merge = separate[:-1]+(0,)
    split = tuple(int(i==n//2) for i in range(n))
    blocks = tuple(i//4 for i in range(n))
    swap = list(blocks)
    swap[1],swap[-1] = swap[-1],swap[1]
    random = tuple(rng.randrange(max(2,n//4)) for _ in order)
    for p in (separate,merge,merge,joined,joined,split,blocks,blocks,swap,random,separate):
        target = [None]*n
        for i,v in zip(order,p,strict=True):
            target[i] = v
        yield canonical(target)


def direct(n,read,prior=None):
    if prior is not None:
        same,heads = audit_words(prior)
        if (not same or read(same)==len(same)) and read(heads)==1:
            return prior,False
    roots,out = [],[]
    for i in range(n):
        for a in roots:
            if read((a,i,a)) == 3:
                out.append(a)
                break
        else:
            roots.append(i)
            out.append(i)
    return canonical(out),True


def table(p):
    return {(a,b):b if a==b or x!=y else None
            for a,x in enumerate(p) for b,y in enumerate(p)}


def compile_job(target,predicted,word,bg):
    t = Tape(labels_for(target))
    goal = t.effect(bg+word)
    minimum = height(t,word)
    short,ops = reduce_fixed(word)
    assert t.effect(bg+short)==goal
    row = dict(raw=len(word),minimum=minimum,adjacent=len(short),comparisons=ops)
    for name,p in predicted.items():
        out,work = Compiler(table(p),len(p)).run(word)
        effect = t.effect(bg+out) == goal
        row[name] = dict(output=len(out),effect=effect,optimal=effect and len(out)==minimum,work=work)
    return row,t.work


def run():
    lib,experience = seed()
    agents = {k:Learner(lib if k=='live' else deepcopy(lib)) for k in ('live','pair','blank')}
    yield dict(seed=experience)
    for n in (6,24,64):
        rng = Random(831400+n)
        last = tuple(range(n))
        for i,target in enumerate(panel(n,rng)):
            before = agents['live'].map if i else tuple(range(n))
            old = len(lib.rules)
            scores,pred = {},{}
            for mode in (*agents,'direct','insert'):
                meter = Lab(target)
                if mode in agents:
                    pred[mode],trace = agents[mode].inspect(n,meter,mode)
                else:
                    pred[mode],rebuilt = direct(n,meter,last if mode=='direct' else None)
                    trace = dict(rebuilt=rebuilt)
                    if mode=='direct':
                        last = pred[mode]
                assert meter.work['reads']==meter.work['restores']
                scores[mode] = dict(exact=pred[mode]==target,bill=meter.work,trace=trace)
            word = tuple(rng.randrange(n) for _ in range(2048))
            bg = tuple(rng.randrange(n) for _ in range(79))
            # Identical tables give identical deterministic deployment.
            job,verify = compile_job(target,dict(live=pred['live'],frozen=before),word,bg)
            yield dict(n=n,epoch=i,groups=max(target)+1,frozen=before==target,
                       scores=scores,job=job,verify=verify,new=len(lib.rules)-old)
    yield dict(library=lib.record())
    total = 0
    for n in range(2,9):
        costs = Counter()
        for actual in partitions(n):
            tape = Tape(labels_for(actual))
            for equal in (False,True):
                word = emit(lib.rules[equal],tuple(range(n)))
                expected = lib.responses[equal] if n==2 else (len(word) if equal else 1)
                good = height(tape,word)==expected
                assert good == (canonical(actual)==predict(n,equal))
                total += 1
            costs.update(tape.work)
        yield dict(exhaustive=n,work=costs,cumulative=total)


def main(mode):
    assert mode in ('record','check') and __debug__
    path = Path(__file__).with_name('weave_stream.jsonl')
    old = path.read_bytes().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    for i,row in enumerate(run()):
        data = (json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
        if i<len(old):
            assert old[i] == data
        else:
            assert mode=='record'
            with path.open('ab') as f:
                f.write(data)
        if 'n' in row:
            print(i,row['n'],row['new'],[v['bill']['pulses'] for v in row['scores'].values()],
                  all(v['exact'] for v in row['scores'].values()),row['job']['live']['optimal'])
        elif 'library' in row:
            print(row)
        elif 'exhaustive' in row:
            print(i,row['cumulative'])
    assert len(old)<=i+1==42
    print(mode,'wall',perf_counter()-start,'cpu',process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
