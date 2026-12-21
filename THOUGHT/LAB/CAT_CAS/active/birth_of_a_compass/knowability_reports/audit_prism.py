"""Frozen single trial with blind devices and independent reductions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_prism.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of multi-outcome measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software meters with explicit prices, no hardware claim
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter, process_time

from audit_orbit import halves
from audit_rotor import Tape
from audit_weave import seed
from kinship_proof import height, labels_for
from prism import Planner, analytic, canonical, discover, PRICE

ROOT = Path(__file__).resolve().parent
PLAN = ROOT.parents[3] / '_research/gates/compass-counterfactual/005.plan.json'
STREAM = ROOT / 'prism_stream.jsonl'
PAIRS = ROOT / 'prism_pairs.json'
DIRECT = ('pair','halves','binary','balanced')
MODES = ('live', 'rename', *DIRECT, 'analytic', *(str(i) for i in range(1,9)))


def dump(x):
    return json.dumps(x, sort_keys=True, separators=(',',':'))


class Meter:
    def __init__(self, p):
        self.tape = Tape(labels_for(p))
        self.p = p
        self.longest = 0
        self.trace = sha256()
        self.responses = bytearray()

    def __call__(self, word):
        assert 1 <= len(word) <= 193 and len(self.responses)<40000
        self.longest = max(self.longest,len(word))
        h = height(self.tape,word)
        # Separate projection by group in reverse order.
        reduced = {}
        for a in reversed(word):
            lane = reduced.setdefault(self.p[a],[])
            if lane and lane[-1] == a:
                lane.pop()
            else:
                lane.append(a)
        assert h == sum(map(len,reduced.values()))
        self.trace.update(bytes((len(word),*word,h)))
        self.responses.append(h)
        return h

    def bill(self):
        w = self.tape.work
        assert w['restores'] == len(self.responses)
        return dict(pulses=w['pulses'],routes=w['forks'],reads=w['restores'],
                    longest=self.longest,trace=self.trace.hexdigest(),
                    replies=self.responses.hex())


def direct_pair(n,read):
    # Clean integer output makes a neutral reference unnecessary.
    reps, result = [], []
    for x in range(n):
        for y in reps:
            if read((y,x,y)) == 3:
                result.append(y)
                break
        else:
            reps.append(x)
            result.append(x)
    return canonical(result)


def training():
    lib, lesson = seed()
    meters = [Meter([0,1]),Meter([0,0])]
    code, experiments = discover(lib.base, lambda matched,w: meters[matched](w))
    bills = [m.bill() for m in meters]
    prior = lesson['bill']
    cost = dict(pulses=prior['pulses'] + sum(b['pulses'] for b in bills),
                reads=prior['reads'] + sum(b['reads'] for b in bills),
                routes=prior['forks'] + sum(b['routes'] for b in bills))
    assert cost['reads'] <= 500
    return code, cost, dict(inherited=lesson, bench=bills, experiments=experiments,
                            codes=code, cost=cost)


def make(i):
    rng = Random(917211+i)
    for _ in range(48):
        p = ([j//2 for j in range(64)] if not i else [j//4 for j in range(64)]
             if i==1 else [rng.randrange(32) for _ in range(96)])
        rng.shuffle(p)
        yield tuple(p)


def trial(i, name, records):
    code, charge, ledger = training()
    records.append(dict(name=name, discovery=ledger))
    controllers = {mode:Planner(code if mode not in DIRECT+('analytic',) else analytic(),
                           int(mode) if mode.isdigit() else 1 if mode=='binary' else 8,
                           mode=='balanced') for mode in MODES}
    totals = {k:Counter() if k in DIRECT+('analytic',) else Counter(charge) for k in MODES}
    usage = {k:Counter() for k in MODES}
    noise = 0
    for index, p in enumerate(make(i)):
        outcomes = {}
        for mode, planner in controllers.items():
            meter = Meter(tuple(95-x for x in p) if mode=='rename' else p)
            if mode == 'halves':
                answer = halves(len(p),meter)
            elif mode == 'pair':
                answer = direct_pair(len(p),meter)
            else:
                answer = planner.infer(len(p),meter,usage[mode])
            assert answer == canonical(p)
            bill = meter.bill()
            outcomes[mode] = bill
            costs = totals[mode]
            for k in ('reads','pulses','routes'):
                costs[k] += bill[k]
            costs['max word'] = max(costs['max word'],bill['longest'])
            costs['max reads per map'] = max(costs['max reads per map'],bill['reads'])
        noise += int(outcomes['live'] != outcomes['rename'])
        records.append(dict(index=index, groups=p, outcomes=outcomes))
    for mode, costs in totals.items():
        costs['training reads'] = 0 if mode in DIRECT+('analytic',) else charge['reads']
        costs['value'] = costs['pulses'] + PRICE*costs['reads']
    records.append(dict(name=name, totals=totals, usage=usage,
                        planner={k:dict(choices=v.plans,work=v.work) for k,v in controllers.items()}))
    def arm(k):
        return dict(value=totals[k]['value'],
                    costs={c:totals[k][c] for c in ('max word','max reads per map','training reads')})
    best = min(DIRECT, key=lambda k:totals[k]['value'])
    print(name,'best',best,{k:v['value'] for k,v in totals.items()},'noise',noise)
    return dict(candidate=arm('live'), baseline=arm(best), uncertainty=0, valid=True,
                signal=max(0,totals['1']['value']-totals['live']['value']),noise=noise)


def run(action):
    assert __debug__ and action in ('record','check')
    raw = PLAN.read_bytes()
    names = json.loads(raw)['holdouts']
    t,c = perf_counter(),process_time()
    records = []
    rows = {name:trial(i,name,records) for i,name in enumerate(names)}
    pairs = dict(plan_sha256=sha256(raw).hexdigest(),trials=['one-prism-stream'],rows=rows)
    for path,text in ((STREAM,''.join(dump(x)+'\n' for x in records)),
                      (PAIRS,json.dumps(pairs,sort_keys=True,indent=2)+'\n')):
        if action=='record':
            with path.open('xb') as f:
                f.write(text.encode())
        assert path.read_bytes()==text.encode()
        print(path.name,sha256(text.encode()).hexdigest())
    print('wall',perf_counter()-t,'cpu',process_time()-c,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    run(sys.argv[1])
