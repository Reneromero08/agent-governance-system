"""Test experimental continuations and partition update effects on exact forecasts.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_continuations.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, falsifying partition closure and reusing experimental continuations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from collections import Counter
from resource import getrusage, RUSAGE_SELF
from time import process_time
import sys
import torch

from audit_coframe import (ROOT, digest, pack, open_record, seal, verify, predict,
                           preflight as signed_rules, WARM, World, interventions)
from coframe import acquire as baseline
from coframe_depth import compact
from continuation_depth import certify, cuts, routes, flags
from rivals import acquire as coverage
from continuations import acquire, NEURAL

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/034.plan.json'
CAP = ROOT/'continuations_capability.plan.json'
DIRECT = ('direct','short','newest','uniform')
STREAM = ('live','rename','terminal','inverse','coverage')
ARMS = NEURAL + ('coverage','equal') + DIRECT
RIVALS = ARMS[2:]


def preflight():
    for path,key in zip((PLAN,CAP,ROOT/'CONTINUATIONS_TEST.md'),(
            '15abdfae3ff2f10a9e7f1b6e9b21023593465279b1d1d7c1a945bec9723d199a',
            'efdf25540316e2d7ad26b7633329538b440ba21a48f7e02b6cfeb4ef1f390ca8',
            '0ee693ce820880a733bd72c72c46fd753b600799763cfc30f5f2b4ace4797b91')):
        assert digest(path.read_bytes())==key
    cfg,price = [json.loads(p.read_bytes()) for p in (CAP,PLAN)]
    assert cfg['holdouts']==price['holdouts']
    _,_,warm = signed_rules()
    verify('Continuation','7bc852c68653d1760b07ac3f3482557ac3909b3084abcda557bc8295388ed265',
           2,'split : q x \u2260 q y','split : q x = q y')
    return cfg,price,warm


def stream(kind,d,n,number,seeds,warm,cfg):
    training = kind == 'training'
    current = dict(seeds,source=seeds['live'],frozen=seeds['live'],warm=warm)
    batch = []
    for j in range(n):
        world = World(kind,d,1000*number+j)
        rows, machines, ep = {}, {}, {}
        for a in STREAM if training else ARMS:
            ask,bill = world.meter(a=='rename')
            weights = current.get(a)
            run = baseline if a in DIRECT else coverage if a=='coverage' else acquire
            state,raw,stats,before = run(a,d,ask,world.seed,weights,save=a=='live' and not training)
            after = state['weights']
            if a in STREAM:
                current[a] = after
            if a == 'live':
                last = raw
                if not training:
                    ep['cert'] = certify(world,state,before)
                    ep['cuts'] = cuts(world,state,before)
            bill['updates'] = stats.get('updates',0)
            log = state['history']
            machines[a] = state['machine']
            rows[a] = dict(log=compact(log),pin=digest(raw),bill=bill,
                           incoming=digest(pack(weights)),outgoing=digest(pack(after)),**stats)
            assert len(log) <= 1+(3*d+1)//2
        if not training:
            words = interventions(world.seed,d,cfg['tests'])
            ep['test_pin'] = digest(pack(words))
            for a, machine in machines.items():
                assert not set(words).intersection(r['word'] for r in rows[a]['log'])
                rows[a]['answers'] = predict(world,machine,words,True)
                assert 'x' not in rows[a]['answers']
            ep['routes'] = routes(world,rows['live']['log'],ep['cuts'],words,rows['live']['answers'])
        assert rows['live'] == rows['rename']
        batch.append(dict(rows=rows,**ep))
    return batch,current,last


def evaluate(train,batch,cfg,price):
    totals, costs, depth, axes = Counter(), {}, [], []
    weights = 0
    metrics = Counter()
    for ep in batch:
        for a,row in ep['rows'].items():
            costs.setdefault(a,Counter()).update(row['bill'])
            totals[a] += row['answers'].count('+')
        metrics.update(flags(ep))
        c = ep['cert']
        depth.append(c['depth'])
        axes.append(c['axis_depth'])
        weights += c['weight']
    for a in STREAM+('frozen','source'):
        for ep in train:
            costs[a].update(ep['rows'][a if a in STREAM else 'live']['bill'])
    for charge in costs.values():
        assert all(0<=charge[k]<=limit for k,limit in price['caps'].items())
    best = max(RIVALS,key=totals.get)
    values = dict(**metrics,intervention=totals['live']-totals['terminal'],
                  strict_depth=sum(t>=3 for t in depth),axis_depth=sum(t>=3 for t in axes),
                  weight_link=weights,transfer=totals['source']-totals['warm'],
                  learning=totals['live']-max(totals['equal'],totals['inverse'],totals['frozen']))
    checks = {a:values[a]>=v for a,v in cfg['criteria'].items()}
    def price_of(a):
        return dict(value=totals[a],costs=dict(costs[a]))
    return (dict(wins=totals,bills=costs,depth=depth,axes=axes,values=values,checks=checks,best=best),
            dict(candidate=price_of('live'),baseline=price_of(best),signal=max(0,values['intervention']),
                 noise=0,uncertainty=0,valid=True))


def main(record):
    assert __debug__
    t = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,price,warm = preflight()
    if record:
        assert not (ROOT/'continuations_training.jsonl').exists()

    def write(kind,batch,packet):
        seal('continuations_'+kind+'.jsonl',b''.join(pack(e)+b'\n' for e in batch),record)
        wrapper = dict(research_gate='diagnostic continuation checkpoint only',
                       holo=json.loads(packet))
        assert pack(wrapper['holo'])==packet
        seal('continuations_'+kind+'.packet.json',pack(wrapper),record)

    train,seeds,raw = stream('training',*cfg['training'],dict.fromkeys(STREAM,warm),warm,cfg)
    write('training',train,raw)
    stats,pairs = {},{}
    for key in cfg['holdouts']:
        _,family,number = key.split('_')
        batch,_,raw = stream(family[:-2],int(family[-2:]),cfg['devices'],int(number),seeds,warm,cfg)
        write(family,batch,raw)
        s,pair = evaluate(train,batch,cfg,price)
        stats[key],pairs[key] = s,pair
        print(key,s['wins'],s['values'],s['depth'],s['axes'],flush=True)
    verdict = {a:all(s['checks'][a] for s in stats.values()) for a in cfg['criteria']}
    seal('continuations_capability.result.json',pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats,verdict=verdict)),record)
    seal('continuations_pairs.json',pack(dict(plan_sha256=digest(PLAN.read_bytes()),
         trials=['one-continuation-census'],rows=pairs)),record)
    print(verdict,'CPU',process_time()-t,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
