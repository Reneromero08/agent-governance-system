"""Sealed fresh stream, costs, substitutions, and deliberately long paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_gap.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, filling missing proof cells by generating rivals and new detectors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation columns of unknown size
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import perf_counter,process_time

from access import run
from audit_reference import Lab,geometry,verify,load_law
from gap import Memory,discover
from gap_checks import audit,causal
from growth import mix

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[3]/'_research/gates/compass-counterfactual/003.plan.json'


def fresh():
    rngs = [Random(i) for i in range(830501,830504)]
    for _ in range(48):
        for n,name,rng in zip((6,8,9),('uniform6gap','swap8gap','matching9gap'),rngs):
            w = []
            for _ in range(n):
                col = list(range(n))
                if n==6:
                    rng.shuffle(col)
                else:
                    if n==8:
                        swaps = [rng.sample(range(n),2) for _ in range(2)]
                    else:
                        js = list(range(n))
                        rng.shuffle(js)
                        swaps = zip(js[::2],js[1::2])
                    for i,j in swaps:
                        col[i],col[j] = col[j],col[i]
                w.append(col)
            yield name,w


def stress():
    for n in (5,8,12,16):
        w = [list(range(n)) for _ in range(n)]
        path = [0]+list(range(2,n))
        for t,(x,y) in enumerate(zip(path,path[1:])):
            col = w[t%2]
            col[x],col[y] = col[y],col[x]
        yield 'path',w
        yield 'identity',[list(range(n)) for _ in range(n)]
        yield 'cycle',[list(range(1,n))+[0] for _ in range(n)]


class Rename:
    def __init__(self,lab):
        self.lab = lab
        self.sub = str.maketrans('xyz','abc')

    def read(self,c,q):
        return self.lab.read(c.translate(self.sub),q.translate(self.sub))

    def buy(self,c):
        return self.lab.buy(c.translate(self.sub))


def receipt(lab,r):
    assert r['status']=='certified'
    assert len(lab.answers)==r['reads']
    ops = sum(2*q.count('+') for c,q in lab.answers)
    assert ops==r['operations']
    return dict(reads=r['reads'],operations=ops,counters=r.get('counters',0),
                scores=r.get('scores',0),bytes=r['query_bytes'],lamps=len(lab.active)-1,
                bill=r['reads']+ops+512*(len(lab.active)-1),digest=lab.digest.hexdigest())


def census():
    law = load_law()
    mem,shadow = Memory(),Memory()
    for tick,(panel,w) in enumerate(fresh(),1):
        states,minimum = geometry(w,'abc')
        arms = {}
        before = deepcopy(mem)
        for a in ('live','short','self','sham','defer','prepay','pairs'):
            lab = Lab(w,'abc')
            if a=='sham':
                r = discover(Rename(lab),'xyz',shadow)
                assert r['log']==events and shadow.bins==mem.bins and shadow.errors==mem.errors
            elif a in ('defer','prepay','pairs'):
                terms = [mix(x,y) for x,y in product('abc',repeat=2)] if a=='pairs' else []
                r = run(lab,'abc',law,terms,'prepay' if a=='prepay' else 'defer')
                verify(lab,r,states,minimum)
            else:
                r = discover(lab,'abc',mem) if a=='live' else discover(lab,'abc',order=a)
                audit(lab,r,states)
                if a=='live':
                    checks = causal(w,'abc',states,r,before)
                    events = r['log']
            arms[a] = receipt(lab,r)
        noise = int(arms.pop('sham')!=arms['live'])
        assert not noise
        yield dict(tick=tick,panel=panel,states=len(states),arms=arms,events=events,
                   noise=noise,checks=checks)
    for name,w in stress():
        states,minimum = geometry(w,'ab')
        lab = Lab(w,'ab')
        r = discover(lab,'ab',deepcopy(mem))
        audit(lab,r,states)
        live = causal(w,'ab',states,r,mem)
        live.update(receipt(lab,r))

        def old(meter,deny):
            return run(meter,'ab',law,policy='prepay',blocked=deny)
        lab = Lab(w,'ab')
        other = old(lab,lambda p:False)
        verify(lab,other,states,minimum)
        for i,s in enumerate(other['steps']):
            s['batch'] = 0 if s['parent'] is None else i+1
        if other['status']=='certified':
            legacy = causal(w,'ab',states,other,None,legacy=old)
            legacy.update(receipt(lab,other))
        else:
            assert other['status']=='cap'
            legacy = dict(status='cap',depth=None,rounds=None,reads=other['reads'],
                          operations=other['operations'],digest=lab.digest.hexdigest())
        yield dict(panel=name,size=len(w),states=len(states),live=live,legacy=legacy,
                   events=r['log'])


def score(data):
    rows = {}
    for panel in json.loads(PLAN.read_text())['holdouts']:
        cases = [r for r in data if r['panel']==panel]
        assert len(cases)==48
        totals = {a:sum(r['arms'][a]['bill'] for r in cases) for a in cases[0]['arms']}
        best = min((a for a in totals if a!='live'),key=totals.get)
        print(panel,totals,best)

        def record(a):
            def peak(k):
                return max(r['arms'][a][k] for r in cases)
            return dict(value=totals[a]/48,costs={'max reads':peak('reads'),
                'max operations':peak('operations'),'memory counters':peak('counters')})
        rows[panel] = dict(candidate=record('live'),baseline=record(best),
             valid=True,noise=sum(r['noise'] for r in cases),uncertainty=0,
             signal=max(0,totals['short']-totals['live'])/48)
    return dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),trials=['gap'],rows=rows)


def main(write):
    wall,cpu = perf_counter(),process_time()
    data = []
    path = HERE/'gap_stream.jsonl'
    prior = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as ledger:
        for row in census():
            line = json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
            if len(data)<len(prior):
                assert prior[len(data)]==line
            else:
                assert write
                ledger.write(line)
                ledger.flush()
            data.append(row)
        assert len(data)==156 and len(prior)<=len(data)
    result = json.dumps(score(data),indent=2,sort_keys=True)+'\n'
    path = HERE/'gap_pairs.json'
    if write:
        with path.open('x') as out:
            out.write(result)
    else:
        assert result==path.read_text()
    print('elapsed cpu peak KiB',perf_counter()-wall,process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
