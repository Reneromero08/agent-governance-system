"""Independently audit the frozen ledger without calling the learner or its service.

FRAME: readout
OFF-FRAME: identifying anonymous dispatcher configurations by opaque response equality
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_language.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing transferable instruments across noncommuting protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic software services, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path
from random import Random
from time import process_time
import json
from audit_vantage import open_record

BASE = Path(__file__).parent
DATA = BASE/'protocol_language'
GATE = BASE.parents[3]/'_research/gates/compass-counterfactual/022.plan.json'


def load(ext):
    return json.loads(Path(str(DATA)+ext).read_bytes())


def decode(tree):
    if isinstance(tree,str):
        assert tree in ('X','Y')
        return tree,0
    a,c = decode(tree[1])
    ai = a.swapcase()[::-1]
    if tree[0]=='inverse':
        return ai,c+1
    b,d = decode(tree[2])
    bi = b.swapcase()[::-1]
    return {'join':a+b,'difference':a+bi,'transport':a+b+ai,
            'commutator':a+b+ai+bi}[tree[0]],c+d+1


def universe():
    out = []
    for i in range(1,7):
        for t in product('XYxy',repeat=i):
            if all(a!=b.swapcase() for a,b in zip(t,t[1:])):
                out.append(''.join(t))
    return out


def verify_costs(words):
    # Independent minimum syntax costs via all contiguous decompositions.
    costs = {'X':0,'Y':0,'x':1,'y':1}
    def rev(s):
        return s.swapcase()[::-1]
    for n in range(2,7):
        layer = [w for w in words if len(w)==n]
        for w in layer:
            options = []
            for i in range(1,n):
                a,b = w[:i],w[i:]
                options.extend((costs[a]+costs[b],costs[a]+costs[rev(b)]))
                if 2*i<n and w[-i:]==rev(a):
                    options.append(costs[a]+costs[w[i:-i]])
                if n%2==0 and i<n//2:
                    z = w[i:n//2]
                    if w[n//2:]==rev(a)+rev(z):
                        options.append(costs[a]+costs[z])
            costs[w] = 1+min(options)
        for w in layer:
            costs[w] = min(costs[w],1+costs[rev(w)])
    return costs


def make(r,kind,m):
    n = {'training':30,'ring5':35,'grid7':49,'layer5':55}[kind]
    indices = list(range(n))
    def shuffled(v):
        y = list(v)
        r.shuffle(y)
        return y
    def assemble(parts):
        perm = indices.copy()
        for block in parts:
            for j,x in enumerate(block):
                perm[block[j-1]] = x
        return perm
    def flat():
        seq = shuffled(indices)
        return assemble([seq[i:i+m] for i in range(0,n,m)])
    if kind=='grid7':
        return (assemble([shuffled(indices[i:i+7]) for i in range(0,n,7)]),
                assemble([shuffled(indices[i::7]) for i in range(7)]))
    if kind=='layer5':
        cuts = [indices[i:i+11] for i in range(0,n,11)]
        p = [shuffled(v) for v in cuts]
        return (assemble([row[i:i+5] for row in p for i in (0,5)]),
                assemble(zip(*(shuffled(v) for v in cuts))))
    return flat(),flat()


def columns(pair,m):
    a,b = pair
    idx = list(range(len(a)))
    letter = {'X':a,'Y':b,'x':[a.index(i) for i in idx],'y':[b.index(i) for i in idx]}
    for p in pair:
        v = idx
        for _ in range(m):
            v = [p[i] for i in v]
        assert v==idx

    def form(w):
        # Follow each orbit under the whole word, without building products.
        remaining = set(idx)
        sizes = Counter()
        while remaining:
            start = next(iter(remaining))
            j,d = start,0
            while True:
                remaining.remove(j)
                for tok in w:
                    j = letter[tok][j]
                d += 1
                if j==start:
                    break
            sizes[d] += 1
        return sizes

    seen = {}
    def split(w):
        if w not in seen:
            # Switching both signs and inverting the product gives reversal.
            seen[w] = int(form(w)!=form(w[::-1]))
        return seen[w]
    return split


def legacy(m):
    return ['X'*i+'Y'*j for i,j in product(range(m),repeat=2)]


def discovery(words):
    rec = load('_discovery.json')
    rng = Random(460300)
    sensors = [columns(make(rng,'training',3),3) for _ in range(32)]
    assert rec['noise']==0 and rec['legacy_gaps']==32
    costs = verify_costs(words)
    attempts = []
    for (word,mask),expected in zip(rec['queries'],legacy(3)+words,strict=True):
        assert word==expected and mask==sum(f(word)<<i for i,f in enumerate(sensors))
    assert all(not v for _,v in rec['queries'][:9])
    for w,mask in rec['queries'][9:]:
        attempts.append([w,costs[w],mask.bit_count()])
    assert attempts==rec['attempts']
    slot = open_record(DATA.with_suffix('.holo').read_bytes(),rec['pin'],
                       'compass.protocol-language.v1')
    assert set(slot)=={'slot'}
    ranking = sorted((-g,len(w),c,w) for w,c,g in attempts if g and len(set(w.upper()))==2)
    chosen = None
    if ranking:
        chosen,cost = decode(slot['slot'])
        assert (chosen,cost)==(ranking[0][-1],ranking[0][2])
    else:
        assert slot['slot'] is None
    assert rec['calls']==64*len(rec['queries'])
    assert rec['input_bytes']==64*sum(len(w) for w,_ in rec['queries'])
    assert rec['max_word_bytes']==max(len(w) for w,_ in rec['queries'])
    print('training',len(attempts),'useful',len(ranking),'best',ranking[:1])
    return rec,chosen


def verify():
    start = process_time()
    words = universe()
    rec,chosen = discovery(words)
    plan = json.loads(GATE.read_bytes())
    pairs = load('_pairs.json')
    assert pairs['plan_sha256']==sha256(GATE.read_bytes()).hexdigest()
    summary = load('_bills.json')
    rows = list(map(json.loads,Path(str(DATA)+'_stream.jsonl').read_bytes().splitlines()))
    assert len(rows)==288
    mixed = [w for w in words if len(set(w.upper()))==2]
    pool = [w for w in mixed if len(w)==6]
    short = [w for w in mixed if any(w[i].upper()!=w[i+1].upper()
             and w[i+1].upper() in w[:i+1].upper() for i in range(len(w)-1))][:8]
    arms = ('live','deletion','legacy','commutator','shortlex','single','fresh','rename')
    for i,key in enumerate(plan['holdouts']):
        kind,seed = key.split('_')
        seed,m = int(seed),int(kind[-1])
        counts = Counter({a:0 for a in arms})
        bills = {a:Counter({k:0 for k in plan['caps']}) for a in arms}
        for a in ('live','deletion','rename'):
            for k in ('calls','input_bytes','max_word_bytes'):
                bills[a][k] = rec[k]
        noncommuting = 0
        resolved = Counter()
        used = set()
        for j,d in enumerate(rows[96*i:96*(i+1)]):
            assert (d['family'],d['index'])==(key,j)
            r = Random(seed*1000+j)
            maps = [make(r,kind,m) for _ in range(4)]
            ref,blind = list(range(16)),list(range(16))
            r.shuffle(ref)
            r.shuffle(blind)
            assert (ref,blind)==(d['ref'],d['blind'])
            bank = [columns(p,m) for p in maps]
            for a,b in maps:
                noncommuting += any(a[b[k]]!=b[a[k]] for k in range(len(a)))
            rnd = Random(seed*1000+j+9000000000)
            picks = [rnd.choice(pool) for _ in range(32)]
            for c,base in enumerate(d['legacy']):
                assert base==[[w,0] for w in legacy(m)]
                assert all(bank[c](w)==0 for w,_ in base)
                bind = [[u,v] for u,v in product(range(m),repeat=2)
                        if gcd(u,m)==gcd(v,m)==1]
                Random(seed*10000+j*10+c).shuffle(bind)
                assert bind[:8]==d['bindings'][c]
            assert d['arms']['live']==d['arms']['rename']
            assert d['arms']['legacy']==d['arms']['deletion']
            for name,rr in d['arms'].items():
                bill = bills[name]
                visible = 0
                for c,extra in enumerate(rr['extra']):
                    rules = {'live':[chosen]*8,'rename':[chosen]*8,'legacy':[],
                             'deletion':[],'shortlex':short,'commutator':['XYxy']*8,
                             'single':[picks[0]]*8,'fresh':picks[8*c:8*c+8]}[name]
                    expected = []
                    for op,(x,y) in zip(rules,d['bindings'][c]):
                        if op is None:
                            break
                        w = ''.join(t*(x if t in 'Xx' else y) for t in op)
                        yes = bank[c](w)
                        bits = sum(((h^ref[0])>>c&1)<<k for k,h in enumerate(ref+blind))
                        expected.append([w,yes*bits])
                        if name=='live':
                            used.add(w)
                        if yes:
                            visible |= 1<<c
                            break
                    assert extra==expected
                    lengths = [len(w) for w,v in d['legacy'][c]+extra]
                    bill['calls'] += 32*len(lengths)
                    bill['input_bytes'] += 32*sum(lengths)
                    bill['max_word_bytes'] = max(bill['max_word_bytes'],max(lengths))
                    bill['expanded_columns_per_channel'] = max(
                        bill['expanded_columns_per_channel'],len(extra))
                resolved[name] += visible.bit_count()
                counts[name] += int(visible==15)
                answers = [ref.index(h) if visible==15 else None for h in blind]
                assert answers==rr['answers']
        top = max(arms[2:-1],key=counts.get)
        assert summary[key]==dict(best=top,bills=bills,counts=counts)
        s = pairs['rows'][key]
        assert s['candidate']==dict(value=counts['live'],costs=bills['live'])
        assert s['baseline']==dict(value=counts[top],costs=bills[top])
        assert s['signal']==counts['live']-counts['deletion'] and s['noise']==0
        assert s['valid']==(counts['live']==96 and counts['deletion']==counts['legacy']==0
                             and all(b[k]<=cap for b in bills.values() for k,cap in plan['caps'].items()))
        print(key,'complete',counts,'channels',resolved,'noncommuting',noncommuting,
              'distinct live expansions',len(used))
    print('verified seconds',process_time()-start)


if __name__=='__main__':
    assert __debug__
    verify()
