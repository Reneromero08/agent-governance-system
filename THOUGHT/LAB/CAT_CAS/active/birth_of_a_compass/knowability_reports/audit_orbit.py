"""Blind scalar instruments, restore checks and transfer to hidden partitions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_orbit.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing experiment composition and a law for its readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible stacks with opaque scalar meters, no hardware claim
"""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter,process_time

from audit_weave import seed,table
from audit_rotor import Tape
from kinship_proof import labels_for,height
from orbit import Investigator,Stop
from rotor import Compiler,reduce_fixed
from weave import canonical


def scales(i,h):
    return (h,7+5*h,2**h+3,Fraction(h,h+3),7+5*h,h,h*h)[i]


class Scope:
    def __init__(self,p,i,pilot=False,oracle=False):
        self.t = Tape(labels_for(p))
        self.n,self.i,self.pilot,self.oracle = len(p),i,pilot,oracle
        self.cache = {}
        self.cost = self.t.work

    def __call__(self,w):
        assert 1<=len(w)<=2*self.n+1
        if w not in self.cache:
            h = height(self.t,w)
            y = Fraction(h if self.oracle else scales(self.i,h))
            bits = max(y.numerator.bit_length(),y.denominator.bit_length())
            self.cost['reads'] += 1
            self.cost['largest_bits'] = max(bits,self.cost['largest_bits'])
            self.cost['longest'] = max(len(w),self.cost['longest'])
            if self.pilot:
                assert bits<=128 and self.cost['reads']<=2500
            else:
                assert self.cost['reads']<=4*self.n*self.n
            assert self.cost['restores']==self.cost['reads']
            self.cache[w] = y
        else:
            self.cost['cache_hits'] += 1
        return self.cache[w]


def insertion(n,read,screen):
    neutral = read((0,))
    if screen:
        seq = tuple(range(n))
        if read(seq+seq[:-1])==neutral:
            return seq
    roots,answer = [],[]
    for i in range(n):
        for a in roots:
            if read((a,i,a))!=neutral:
                answer.append(a)
                break
        else:
            roots.append(i)
            answer.append(i)
    return canonical(answer)


def halves(n,read):
    answer = [None]*n
    left = list(range(n))
    while left:
        a = left[0]
        def measure(s):
            return int((read(tuple(s)+(a,)+tuple(reversed(s)))-1)/2)
        def fill(s,k):
            if k==0:
                return
            if k==len(s):
                for x in s:
                    answer[x] = a
                return
            l,r = s[:len(s)//2],s[len(s)//2:]
            j = measure(l)
            fill(l,j)
            fill(r,k-j)
        answer[a] = a
        if left[1:]:
            fill(left[1:],measure(left[1:]))
        left = [x for x in left if answer[x] is None]
    return canonical(answer)


def prepare(agent,p,i):
    meter = Scope(p,i,pilot=True)
    a = p.index(0)
    trace = {}
    try:
        agent.calibrate(a,tuple(x for x in range(len(p)) if x!=a),meter,trace)
    except Stop as exc:
        trace['stop'] = str(exc)
    return dict(bill=meter.cost,trace=trace)


def score(agents,p,i):
    scores = {}
    for mode in (*agents,'pair','halves','screen'):
        meter = Scope(p,i,oracle=mode=='halves')
        work = Counter()
        stop = None
        try:
            if mode in agents:
                q = canonical(agents[mode].recover(len(p),meter,work))
            elif mode=='halves':
                q = halves(len(p),meter)
            else:
                q = insertion(len(p),meter,mode=='screen')
        except Stop as exc:
            q,stop = None,str(exc)
        if mode=='live':
            chosen = q
        if mode=='pair' and chosen is None:
            chosen = q
        scores[mode] = dict(exact=q==p if q is not None else None,
                            bill=meter.cost,work=work,stop=stop)
    return scores,chosen


def job(rng,p,chosen):
    # Only use this common deployment score when the returned table is exact.
    n = len(p)
    t = Tape(labels_for(p))
    word = tuple(rng.randrange(n) for _ in range(4096))
    bg = tuple(rng.randrange(n) for _ in range(101))
    goal = t.effect(bg+word)
    bound = height(t,word)
    adj,comp = reduce_fixed(word)
    assert t.effect(bg+adj)==goal
    out,work = Compiler(table(chosen),n).run(word)
    return dict(bound=bound,adjacent=len(adj),comparisons=comp,output=len(out),
                exact=len(out)==bound and t.effect(bg+out)==goal,work=work,verify=t.work)


def stream():
    lib,experience = seed()
    agents = dict(live=Investigator(lib),fixed=Investigator(lib,revise=False),
                  locked=Investigator(lib,promotion=False))
    yield dict(seed=experience)
    for i in range(7):
        rng = Random(864200+i)
        pilot = [0]*5+[1,1,2]
        rng.shuffle(pilot)
        agents['cold'] = Investigator(lib)
        training = {mode:prepare(agent,pilot,i) for mode,agent in agents.items()}
        yield dict(index=i,training=training)
        for name,n in [('single',32),('together',32),('six',48),('mixed',64)]:
            p = (list(range(n)) if name=='single' else [0]*n if name=='together'
                 else [x//6 for x in range(n)] if name=='six'
                 else [rng.randrange(13) for _ in range(n)])
            rng.shuffle(p)
            p = canonical(p)
            scores,chosen = score(agents,p,i)
            yield dict(index=i,name=name,n=n,groups=max(p)+1,scores=scores,job=job(rng,p,chosen))
    yield dict(planning=agents['live'].planner.work,
               open=[row[2] for row in agents['live'].planner.open],
               models=agents['live'].models)


def main(mode):
    assert mode in ('record','check') and __debug__
    path = Path(__file__).with_name('orbit_stream.jsonl')
    old = path.read_bytes().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    for i,row in enumerate(stream()):
        data = (json.dumps(row,sort_keys=True,separators=(',',':'),default=str)+'\n').encode()
        if i<len(old):
            assert old[i]==data
        else:
            assert mode=='record'
            with path.open('ab') as f:
                f.write(data)
        if 'training' in row:
            x = row['training']['live']
            print(row['index'],x['bill'],{k:v for k,v in x['trace'].items() if k not in
                  ('reject','bad_models','path')},flush=True)
        if 'scores' in row:
            print(row['name'],[(m,v['exact'],v['bill'].get('reads',0)) for m,v in row['scores'].items()])
        if 'planning' in row:
            print(row)
    assert len(old)<=i+1==37
    print(mode,'wall',perf_counter()-start,'cpu',process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
