"""All read orders, permanent erasures and metered unrestricted outputs.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_output_retirement
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error retire_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from math import comb, lcm
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("assertions required")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as core


def bits(z,w):
    return tuple(z>>j&1 for j in range(w))


def answer(x):
    q,y = core.oracle_balanced_s5_pingpong(x,len(x))
    return (q<<len(x)) + sum(v<<i for i,v in enumerate(y))


def offsets(indices):
    out = [0]
    for j in indices:
        out.extend([v+(1<<j) for v in out])
    return out


def census(w,F):
    rows = []
    for r in range(1,w+1):
        worst = [1]*(1<<w)
        histogram = Counter()
        for free in combinations(range(w),r):
            suffix = offsets(free)
            fixed = offsets(j for j in range(w) if j not in free)
            classes = {}
            for p in fixed:
                y = [F[p+s] for s in suffix]
                # Forget constant ones. A varying column keeps its polarity.
                ones = y[0]
                for v in y:
                    ones &= v
                key = tuple(v^ones for v in y)
                classes.setdefault(key,[]).append(p)
            if free == tuple(range(w-r,w)):
                prefix = len(classes)
            for group in classes.values():
                n = len(group)
                histogram[n] += 1
                if n>1:
                    for p in group:
                        for s in suffix:
                            worst[p+s] = max(worst[p+s],n)
        counts = Counter(worst)
        den = lcm(*counts)
        num = sum(n*(den//m) for m,n in counts.items())
        scale = den<<r
        states = (num+scale-1)//scale
        assert states<=prefix and sum(m*n for m,n in histogram.items()) == comb(w,r)*2**(w-r)
        rows.append(dict(r=r,groups=histogram,worst=counts,prefix=prefix,states=states,
                         lower_bits=(states-1).bit_length()))
    return rows


def family():
    rows = {}
    for w in (4,6,8,10,12):
        F = [answer(bits(z,w)) for z in range(1<<w)]
        assert len(set(F))==len(F)
        rows[w] = census(w,F)
    N = 256
    local = census(8,list(range(N)))
    dense = census(8,[z^(511 if z.bit_count()%2 else 0) for z in range(N)])
    assert all(row['states']==1 for row in local)
    assert all(row['states']==2**(8-row['r']) for row in dense[1:])
    return dict(s5=rows,identity=local,parity=dense)


from candidates import cand_s5_retire as alg


class Source:
    def __init__(self,x):
        self.x = x
        self.read = []

    def __len__(self):
        return len(self.x)

    def __getitem__(self,i):
        assert 0<=i<len(self.x) and i not in self.read
        self.read.append(i)
        return self.x[i]


def price(w):
    n = w+7
    k = n.bit_length()
    base = 8*k+48
    peak = base+4*n+2*w-2
    return dict(direct=w+6*w.bit_length()+32,bare=w+7,clean=peak,dirty=peak+1,
                probes=w,after_build=base+1+4*n,last_cut=base+1+2*n,
                gates=4*w*w,direct_gates=w*w,score_tests=4*n)


def run(x,expected,d,seed=None,fixed=False,fault=None):
    w = len(x)
    src = Source(x)
    stream = []
    sink = {}
    meter = core.SpaceMeter()
    bank = None if seed is None else [seed]

    def emit(i,v):
        assert 0<=i<w+7 and v in (0,1) and i not in sink
        stage = len(src.read)-(w-2)
        assert stage in (0,1,2)
        stream.append((stage,i,v))
        sink[i] = v ^ int(fault=='sink' and stage<2)

    alg.retire(src,w,core.S5,meter,emit,bank,fixed,fault)
    meter.assert_balanced()
    assert meter.peak_total_bits == d['dirty' if bank else 'clean']
    assert len(sink)==w+7 and len(src.read)==w
    assert src.read[:-2]==list(range(w-2))
    branch = src.read[-2]-(w-2)
    assert branch in (0,1) and not (branch and fixed)
    changed = sum(v != (expected>>i&1) for i,v in sink.items())
    if fault not in ('orientation','sink'):
        assert changed==0
    if bank and fault!='repair':
        assert bank==[seed]
    return (branch,stream),changed,bool(bank and bank!=[seed])


def batch(w,words,break_it):
    d = price(w)
    digest = sha256()
    counts = Counter()
    census = Counter()
    for x in words:
        value = answer(x)
        q,y = core._baseline_direct_s5(x,w,core.S5,(meter:=core.SpaceMeter()))
        meter.assert_balanced()
        assert meter.peak_total_bits==d['bare'] and y+bits(q,7)==bits(value,w+7)
        digest.update(bytes(x+bits(value,w+7)))
        clean = run(x,value,d)[0]
        fixed = run(x,value,d,fixed=True)[0]
        count = Counter(a for a,i,v in clean[1])
        late = sum(a==2 for a,i,v in fixed[1])
        counts.update(dict(cases=1,early=count[0],middle=count[1],late=count[2],
                           switched=clean[0],fixed_late=late,better=int(count[2]<late),
                           worse=int(count[2]>late),ties=int(count[2]==late)))
        census[(clean[0],count[0],count[2],late)] += 1
        for seed in (0,1):
            assert run(x,value,d,seed)[0]==clean
            if break_it:
                sink,flips,_ = run(x,value,d,seed,fault='sink')
                assert sink==clean and flips==count[0]+count[1]
                _,err,_ = run(x,value,d,seed,fault='orientation')
                _,_,damaged = run(x,value,d,seed,fault='repair')
                assert err == seed*count[2] and damaged==bool(x[-1-clean[0]])
                counts.update(dict(sink_flips=flips,wrong=int(bool(err)),damaged=int(damaged)))
    return dict(w=w,cost=d,counts=counts,digest=digest.hexdigest(),
                distribution=[[*key,n] for key,n in sorted(census.items())])


def small():
    return [batch(w,product((0,1),repeat=w),True) for w in range(2,11)]


def transfer():
    rng = Random(22053505)
    rows = []
    for w in (8,16,32,64,128):
        words = [bits(rng.getrandbits(w),w) for _ in range(8)] + [(0,)*w,(1,)*w,(0,1)*(w//2)]
        rows.append(batch(w,words,False))
    return rows


def main():
    files = [Path(__file__),Path(core.__file__),Path(alg.__file__),
             HERE/'RETIRE.md',HERE/'retire_audit.py',HERE/'endpoint_audit.py',
             HERE/'endpoint_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  cuts=family(),small=small(),transfer=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'retire_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if path.read_text()!=data:
            raise ValueError('receipt mismatch')
    else:
        raise SystemExit('use --record or --verify')
    print(path.name,sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
