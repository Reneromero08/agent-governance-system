"""Reversible lanes, blinded token channels, retained and erased controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_trace.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering sufficient observations under overlapping interference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible shared lanes and anonymous tokens, no hardware claim
"""
from collections import Counter
from itertools import combinations,permutations,product
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter,process_time

from audit_orbit import prepare,seed,Investigator
from rotor import reduce_fixed
from trace_sensor import Compiler,Channel,Templates,Ambiguous,LIMIT,REF

N = 48
MODES = ('live','pair','full','old','plain','blank','unpadded','direct')


class Lanes:
    def __init__(self,n,edges):
        names = [*range(n),*REF]
        self.private = {a:[] for a in names}
        self.lanes = {a:[self.private[a]] for a in names}
        self.all = list(self.private.values())
        self.work = Counter()
        for a,b in [*edges,REF]:
            s = []
            self.lanes[a].append(s)
            self.lanes[b].append(s)
            self.all.append(s)

    def run(self,w):
        visits = count = 0
        for a in w:
            row = self.lanes[a]
            count += 1
            visits += len(row)
            if all(s and s[-1]==a for s in row):
                for s in row:
                    s.pop()
            else:
                for s in row:
                    s.append(a)
        self.work['pulses'] += count
        self.work['visits'] += visits

    def trial(self,w,snapshot=False):
        self.run(w)
        result = tuple(map(tuple,self.all)) if snapshot else sum(map(len,self.private.values()))
        self.run(reversed(w))
        assert not any(self.all)
        self.work['restores'] += 1
        return result


def alphabet(i):
    symbols = [object() for _ in range(LIMIT+1)]
    return [symbols[(h,int(h>0),h%4,int(h==9),h%2)[i]] for h in range(LIMIT+1)]


class Device:
    def __init__(self,n,edges,tokens):
        self.lanes = Lanes(n,edges)
        self.tokens = tokens

    def __call__(self,w):
        assert len(w)<=LIMIT
        assert self.lanes.work['restores']<20000
        return self.tokens[self.lanes.trial(w)]


class Direct:
    def __init__(self):
        self.pool = []
        for k in range(1,LIMIT+1):
            for kind in product(range(2),repeat=3):
                nested,l,r = kind
                if nested:
                    heights = (1 if l==r else 0,)+tuple(
                        2*j+1+l+r for j in range(1,k+1))
                else:
                    heights = (k+(l^r),)+(k+l+r,)*k
                length = (2*k+1 if nested else k)+l+r
                for p in range(LIMIT+1-length):
                    self.pool.append((k,kind,p,length+p,tuple(p+x for x in heights)))

    def emit(self,kind,a,items):
        nested,l,r = kind
        core = items[::-1]+(a,)+items if nested else items
        return (a,)*l+core+(a,)*r


def machine(i,j):
    rng = Random(946100+10*i+j)
    order = list(range(N))
    rng.shuffle(order)
    if j==0:
        edges = [e for k in range(0,N,4) for e in combinations(order[k:k+4],2)]
    elif j==1:
        edges = list(zip(order,order[1:]+order[:1]))
    else:
        edges = [e for e in combinations(order,2) if rng.random()<0.25]
    jobs = []
    for task in range(3):
        if task==0:
            w = tuple(x for _ in range(64) for x in rng.sample(order,12)*2)
        elif task==1:
            w = tuple(rng.choice(order) for _ in range(1536))
        else:
            w = tuple(rng.sample(order,24))*64
        bg = tuple(rng.choice(order) for _ in range(101))
        jobs.append((w,bg))
    return edges,jobs


def measure(i,j,channels,tokens):
    edges,jobs = machine(i,j)
    verifier = Lanes(N,edges)
    devices = {m:Device(N,edges,tokens) for m in MODES}
    agents = {m:Compiler(N,channels[m],devices[m]) for m in MODES}
    results = []
    for t,(w,bg) in enumerate(jobs):
        target = verifier.trial(bg+w,True)
        bound = verifier.trial(w)
        adjacent,ops = reduce_fixed(w)
        assert verifier.trial(bg+adjacent,True)==target
        seen = {}
        data = {}
        for mode,agent in agents.items():
            device = devices[mode]
            if mode=='blank':
                agent = Compiler(N,channels[mode],device)
            before = device.lanes.work.copy()
            agent.work.clear()
            try:
                if mode=='full' and t==0:
                    for x,y in combinations(range(N),2):
                        agent.independent(x,{y})
                out = agent.compile(w)
                if out not in seen:
                    seen[out] = verifier.trial(bg+out,True)==target
                status = 'correct' if seen[out] and len(out)==bound else 'error'
                result = dict(status=status,output=len(out))
            except Ambiguous as exc:
                result = dict(status='abstain',unresolved=exc.args[0])
            result.update(bill=device.lanes.work-before,work=agent.work.copy(),
                          stored=agent.inventory())
            data[mode] = result
        results.append(dict(task=t,raw=len(w),bound=bound,adjacent=len(adjacent),ops=ops,scores=data))
    return dict(i=i,j=j,edges=len(edges),jobs=results,verify=verifier.work)


def history():
    lib,exp = seed()
    pilot = [0]*5+[1,1,2]
    Random(864200).shuffle(pilot)
    orbit = Investigator(lib)
    old = prepare(orbit,pilot,0)
    templates = Templates(orbit.rule,lib.base)
    return templates,dict(seed=exp['bill'],orbit=old['bill'],rule=orbit.rule,
                          work=templates.work,programs=len(templates.pool))


def stream():
    templates,base = history()
    yield base
    for i in range(5):
        tokens = alphabet(i)
        channels = {}
        bills = {}
        for m in MODES:
            device = Device(0,[],tokens)
            if m=='direct':
                channels[m] = Channel(Direct(),lambda w:tokens[len(w)])
            else:
                channels[m] = Channel(templates,device,m)
            bills[m] = device.lanes.work
        for j in range(3):
            yield measure(i,j,channels,tokens)
        yield dict(i=i,calibration=bills,summary={m:c.summary() for m,c in channels.items()})


def graphs():
    # Projection check independent of the charged pilot or real token map.
    templates,_ = history()
    assert sorted(templates.pool)==sorted(Direct().pool)
    counts = Counter()
    for n in range(2,6):
        all_edges = list(combinations(range(n),2))
        for mask in range(1<<len(all_edges)):
            edges = [e for j,e in enumerate(all_edges) if mask>>j&1]
            neighbors = {x:set() for x in range(n)}
            for a,b in edges:
                neighbors[a].add(b)
                neighbors[b].add(a)
            t = Lanes(n,edges)
            for k in range(1,n):
                for seq in permutations(range(n),k+1):
                    a,*others = seq
                    matter = not neighbors[a].isdisjoint(others)
                    counts['contexts'] += 1
                    for nested,l,r in product(range(2),repeat=3):
                        word = templates.emit((nested,l,r),a,tuple(others))
                        h = t.trial(word)
                        if nested and matter:
                            assert h in range(3+l+r,2*k+2+l+r,2)
                        else:
                            expected = (1-(l^r) if nested else k+((l+r) if matter else (l^r)))
                            assert h==expected
            counts.update(t.work)
        print(n,dict(counts),flush=True)


def main(mode):
    assert __debug__
    if mode=='graphs':
        graphs()
        return
    assert mode in ('record','check')
    path = Path(__file__).with_name('trace_stream.jsonl')
    old = path.read_bytes().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    for i,row in enumerate(stream()):
        data = (json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
        if i<len(old):
            assert old[i]==data
        else:
            assert mode=='record'
            with path.open('ab') as f:
                f.write(data)
        if 'jobs' in row:
            print(i,row['i'],row['j'],[(x['scores']['live']['status'],
                  x['scores']['live']['bill'].get('pulses',0)) for x in row['jobs']],flush=True)
        else:
            print(i,row.get('programs','channel'),flush=True)
    assert len(old)<=i+1==21
    print(mode,'wall',perf_counter()-start,'cpu',process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
