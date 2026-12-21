"""Independent stack simulator, direct control and sealed replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_rotor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning context substitutions and recursively factoring actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter, process_time

from rotor import Compiler,learn,reduce_fixed


def alphabet(d):
    return [(s,c) for k in range(d+1) for s in product(range(2),repeat=k)
            for c in ((0,1) if k == d else (-1,))]


class Tape:
    def __init__(self,labels):
        self.labels = labels
        self.bits = set()
        self.stacks = {}
        self.work = Counter()

    def run(self,word):
        for a in word:
            path,color = self.labels[a]
            self.work['pulses'] += 1
            self.work['forks'] += len(path)
            v = 1
            for bit in path:
                v = 2*v + (bit ^ (v in self.bits))
            if color == -1:
                self.bits.symmetric_difference_update([v])
            else:
                stack = self.stacks.setdefault(v,[])
                if stack and stack[-1] == color:
                    stack.pop()
                    if not stack:
                        self.stacks.pop(v)
                else:
                    stack.append(color)

    def measure(self,word):
        assert 1 <= len(word) <= 4
        self.run(word)
        value = len(self.bits)+sum(map(len,self.stacks.values()))
        self.work['reads'] += 1
        self.work['forward'] += len(word)
        self.run(reversed(word))
        self.clean()
        n = len(self.labels)
        assert self.work['reads'] <= 2*n**3 + 4*n*n + n
        return value

    def clean(self):
        assert not self.bits and not self.stacks
        self.work['restores'] += 1

    def effect(self,word):
        self.run(word)
        view = (tuple(sorted(self.bits)),tuple(sorted(
            (v,tuple(s)) for v,s in self.stacks.items())))
        self.run(reversed(word))
        self.clean()
        return view


def truth(labels):
    oracle = {}
    for a,(u,i) in enumerate(labels):
        for b,(v,j) in enumerate(labels):
            if a == b:
                c = b
            elif v[:len(u)] == u and len(v)>len(u):
                k = len(u)
                c = labels.index((u+(1-v[k],)+v[k+1:],j))
            elif u[:len(v)] == v:
                c = None
            else:
                c = b
            oracle[a,b] = c
    return oracle


def direct(n,read):
    ids = range(n)
    h = {(a,b):read((a,b,a)) for a in ids for b in ids if a != b}
    down = [{b for b in ids if a != b and h[a,b]==1 and h[b,a]==3} for a in ids]
    up = [{a for a in ids if b in down[a]} for b in ids]
    rules = {}
    for a in ids:
        for b in ids:
            if a == b:
                rules[a,b] = a
            elif h[a,b] == 3:
                rules[a,b] = None
            elif b not in down[a]:
                rules[a,b] = b
            elif (a,b) not in rules:
                # Equal depth, opposite branch, and unpaired. Two different
                # leaves at the same terminal node share a mutual failure.
                options = [c for c in sorted(down[a]) if c != b and
                           len(up[c]) == len(up[b]) and (a,c) not in rules
                           and not (up[b] & up[c] & down[a])
                           and h[b,c] == h[c,b] == 1]
                assert options
                for c in options:
                    if c == options[-1] or read((a,b,a,c)) == 0:
                        rules[a,b],rules[a,c] = c,b
                        break
    return rules


def build(labels):
    n = len(labels)
    oracle = truth(labels)
    costs = {}
    for name in ('live','cold','direct'):
        box = Tape(labels)
        if name == 'direct':
            table = direct(n,box.measure)
            work = {'cells':len(table)}
        else:
            table,work = learn(n,box.measure,name=='live')
        assert table == oracle
        assert box.work['pulses'] == 2*box.work['forward']
        costs[name] = dict(box.work,**work)
        if name == 'live':
            learner = Compiler(table,n)
    return learner,costs


def exhaustive():
    labels = alphabet(1)
    learner,costs = build(labels)
    t = Tape(labels)
    distances = {}
    pairs = 0
    for k in range(6):
        for w in product(range(5),repeat=k):
            out,_ = learner.run(w)
            state = t.effect(w)
            assert distances.setdefault(state,k) == len(out)
            for l in range(3):
                for bg in product(range(5),repeat=l):
                    assert t.effect(bg+w) == t.effect(bg+out)
                    pairs += 1
    return dict(exhaustive=pairs,states=len(distances),calibration=costs,verify=t.work)


def experiment(d,j):
    seed = 817300+10*d+j
    rng = Random(seed)
    labels = alphabet(d)
    rng.shuffle(labels)
    n = len(labels)
    learner,costs = build(labels)
    t = Tape(labels)
    def sample(size):
        return tuple(rng.randrange(n) for _ in range(size))
    jobs = {}
    for name,k in [('uniform',2048),('return',512),('repeat',17)]:
        w = sample(k)
        if name == 'return':
            w += w[::-1]
        elif name == 'repeat':
            w *= 128
        bg = sample(97)
        goal = t.effect(bg+w)
        bits,stacks = t.effect(w)
        minimum = len(bits)+sum(len(s) for _,s in stacks)
        live,work = learner.run(w)
        alias,sham = learner.run(w,'alias')
        fixed,cmp1 = reduce_fixed(w,learner.table)
        literal,cmp2 = reduce_fixed(w)
        assert len(live) == minimum <= len(fixed) <= len(w)
        lengths,wrong = {},[]
        for mode,out in [('live',live),('fixed',fixed),('literal',literal),('alias',alias)]:
            lengths[mode] = len(out)
            if t.effect(bg+out) != goal:
                wrong.append(mode)
        assert set(wrong) <= {'alias'}
        jobs[name] = dict(original=len(w),lengths=lengths,wrong=wrong,
                          live=work,alias=sham,fixed_cmp=cmp1,literal_cmp=cmp2)
    return dict(seed=seed,depth=d,n=n,calibration=costs,
                layers=list(map(len,learner.layers)),jobs=jobs,verify=t.work)


def records():
    yield exhaustive()
    for d in range(6):
        for j in range(3):
            yield experiment(d,j)


def main(mode):
    assert mode in ('record','check') and __debug__
    path = Path(__file__).with_name('rotor_stream.jsonl')
    old = path.read_bytes().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    for i,row in enumerate(records()):
        data = (json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
        if i < len(old):
            assert data == old[i]
        else:
            assert mode == 'record'
            with path.open('ab') as f:
                f.write(data)
        print(i,row.get('layers'),flush=True)
    assert len(old)<=i+1==19
    print(mode,'wall',perf_counter()-start,'cpu',process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
