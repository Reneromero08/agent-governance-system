"""Replay contrasting measurements against actual worlds and price every episode.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dispute.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from incompatible past worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references
"""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import perf_counter,process_time

from access import run
from audit_reference import Lab,geometry,load_law,strict,value,verify
from dispute import Archive,STOCKS
from growth import mix

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[3]/'_research/gates/compass-counterfactual/002.plan.json'


def stream():
    def swap(col,rng):
        a,b = rng.sample(range(len(col)),2)
        col[a],col[b] = col[b],col[a]

    def world(n,rng,sparse=False):
        w = [list(range(n)) for _ in range(n)]
        for col in w:
            if sparse:
                swap(col,rng)
                swap(col,rng)
            else:
                rng.shuffle(col)
        return w

    x,y,z = [Random(k) for k in range(779141,779144)]
    pool = [world(6,x) for _ in range(3)]
    base = world(7,y)
    drift = [base]
    for _ in range(3):
        w = [col[:] for col in base]
        swap(w[y.randrange(7)],y)
        drift.append(w)
    for _ in range(96):
        yield 'return6',pool[x.randrange(3)]
        yield 'drift7',drift[y.randrange(4)]
        yield 'new8',world(8,z,True)


def referee(history):
    @lru_cache(None)
    def shortest(a,b):
        # Independent fixed point on actual carriers, no heap or learner IDs.
        u,v = history[a],history[b]
        best = {(i,i):s for i,s in enumerate(STOCKS)}
        while True:
            before = best.copy()
            for ((i,j),q),((x,y),r) in product(before.items(),repeat=2):
                if len(q)+len(r)>256:
                    continue
                dest = u[x][i],v[y][j]
                new = '+'+q+r
                if dest not in best or (len(new),new)<(len(best[dest]),best[dest]):
                    best[dest] = new
            if best==before:
                return min((q for (i,j),q in best.items() if (i==0)!=(j==0)),
                           key=lambda q:(len(q),q),default=None)

    def question(ids):
        return shortest(*sorted(ids[:2])) if len(ids)>1 else None

    def check(ids,trace,w):
        branch = []
        chain = peak = 0
        for q,bit,prior,votes in trace['splits']:
            assert prior==ids and question(ids)==q and bit==int(value(w,q)==0)
            assert votes==[int(value(history[i],q)==0) for i in ids]
            other = [i for i,b in zip(ids,votes) if b!=bit]
            ids = [i for i,b in zip(ids,votes) if b==bit]
            assert other and ids
            actual,opposite = question(ids),question(other)
            branch.append([actual,opposite])
            chain = chain+1 if actual!=opposite else 0
            peak = max(peak,chain)
        assert question(ids) is None
        assert [i for i,_,_ in trace['attempts']]==ids[:len(trace['attempts'])]
        assert any(ok for _,_,ok in trace['attempts']) or len(trace['attempts'])==len(ids)
        return branch,peak
    return check


def measure(lab,r,z,states,minimum):
    verify(lab,r,states,minimum)
    assert r['status']=='certified'
    virtual = z.get('compile',0)+z.get('evaluate',0)
    lamps = len(lab.active)-1
    return dict(reads=r['reads'],ops=r['operations'],bytes=r['query_bytes'],
                lamps=lamps,virtual=virtual,models=z.get('models',0),digest=r['hash'],
                bill=r['reads']+r['operations']+lamps*512+virtual)


def play():
    law = load_law()
    agents = dict(live=Archive(law),sham=Archive(law,reverse=True),
                  sequential=Archive(law,'sequential'),shallow=Archive(law,'shallow'))
    history = {}
    check = referee(history)
    for tick,(panel,w) in enumerate(stream(),1):
        states,minimum = geometry(w,STOCKS)
        arms,traces = {},{}
        before = list(agents['live'].order)
        depth = None
        blocked = []
        for name,agent in agents.items():
            lab = Lab(w,STOCKS)
            r,z = agent.enter(lab)
            arms[name] = measure(lab,r,z,states,minimum)
            traces[name] = z
            if name=='live':
                branch,links = check(before,z,w)
                if z['selected']==tick and not any(c!='a' for c in lab.active
                         if c not in [s['probe'][0] for s in r['steps']]):
                    depth = strict(w,STOCKS,states,r,law,[])
                    blocked = r['ablation']
                memory = len(json.dumps([agent.entries,list(agent.cached.items()),agent.order],
                                        separators=(',',':')))
        noise = int(traces.pop('sham')!=traces['live'])
        noise |= int(arms.pop('sham')!=arms['live'])
        assert not noise
        for name in ('direct','pairs','prepay'):
            lab = Lab(w,STOCKS)
            terms = [mix(x,y) for x,y in product(STOCKS,repeat=2)] if name=='pairs' else []
            r = run(lab,STOCKS,law,terms,'prepay' if name=='prepay' else 'defer')
            arms[name] = measure(lab,r,{},states,minimum)
        history[tick] = w
        yield dict(panel=panel,tick=tick,arms=arms,traces=traces,noise=noise,
                   minimum=minimum,strict=depth,blocked=blocked,branch=branch,
                   links=links,memory=memory)


def score(data):
    rows = {}
    for panel in json.loads(PLAN.read_text())['holdouts']:
        cases = [r for r in data if r['panel']==panel]
        assert len(cases)==96
        totals = {a:sum(r['arms'][a]['bill'] for r in cases) for a in data[0]['arms']}
        rival = min((a for a in totals if a!='live'),key=totals.get)
        print(panel,totals,rival)

        def record(a):
            def peak(k):
                return max(r['arms'][a][k] for r in cases)
            return dict(value=totals[a]/len(cases),costs={
                'max reads':peak('reads'),'max operations':peak('ops'),
                'models':peak('models'),'max virtual products':peak('virtual')})
        rows[panel] = dict(candidate=record('live'),baseline=record(rival),
            signal=max(0,totals['sequential']-totals['live'])/len(cases),
            noise=sum(r['noise'] for r in cases),valid=True,uncertainty=0)
    return dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),trials=['dispute'],rows=rows)


def census(write):
    t,c = perf_counter(),process_time()
    data = []
    with (HERE/'dispute_stream.jsonl').open('x' if write else 'r') as ledger:
        for row in play():
            line = json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
            if write:
                ledger.write(line)
                ledger.flush()
            else:
                assert ledger.readline()==line
            data.append(row)
        if not write:
            assert not ledger.read()
    result = json.dumps(score(data),sort_keys=True,indent=2)+'\n'
    path = HERE/'dispute_pairs.json'
    if write:
        with path.open('x') as out:
            out.write(result)
    else:
        assert result==path.read_text()
    print('elapsed cpu peak KiB',perf_counter()-t,process_time()-c,getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['check'],['record'])
    census(sys.argv[1]=='record')
