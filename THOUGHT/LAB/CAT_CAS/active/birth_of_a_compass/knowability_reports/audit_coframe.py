"""Seal a model before each unseen word panel and retain every control.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from collections import Counter
from resource import getrusage, RUSAGE_SELF
from time import process_time
import sys
import torch

from audit_reflex import ROOT, digest, pack, seal, open_record, verify
from coframe_world import World, interventions
from coframe import acquire, forecast, NEURAL
from coframe_depth import compact, certify

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/032.plan.json'
CAP = ROOT/'coframe_capability.plan.json'
RIVALS = ('direct','short','newest','uniform','source','warm','frozen')
ARMS = ('live','rename')+RIVALS
WARM = 'eaed01012bb28b1a0acd6c2fe5f5a7d3b63a7dc39c060efd129160887f5b851c'


def preflight():
    for path,key in zip((PLAN,CAP,ROOT/'COFRAME_TEST.md'),(
            'b8fb676a6defba6bb41cf0ca397d7ae4b4e944ec3a64b58884f33b74166be0a3',
            '260a7683dd71b9fbe318524b2e9e8fa8273d5ba47cf9247111e840bfa1c6bc46',
            '843e254dc401c6aa93bb8b94970580cf0e015a4339954a04aa78afc5dbf18a47')):
        assert digest(path.read_bytes()) == key
    cfg, price = [json.loads(p.read_bytes()) for p in (CAP,PLAN)]
    assert cfg['holdouts'] == price['holdouts']
    verify('Coframe','e782f19c6f0ae9cbd91e3ec21c580356e3cf7678fa135e136e11a67fffe26364',
           3,'rel (g \u2218 a) f s :=','rel (g \u2218 a) f (!s) :=')
    return cfg,price,open_record((ROOT/'reflex_warm.holo').read_bytes(),WARM,
                                 'compass.reflex.v1')['weights']


def predict(world, machine, words, signed):
    results = []
    for w in words:
        guess = forecast(machine,w,signed)
        if guess is None:
            results.append('-')
            continue
        i, f = guess
        decoded = int(machine['masks'][i],16) ^ (world.ones if f else 0)
        results.append('+' if decoded == world.response(w) else 'x')
    return ''.join(results)


def stream(kind,d,n,number,seeds,warm,cfg):
    training = kind == 'training'
    current = dict(seeds,source=seeds['live'],frozen=seeds['live'],warm=warm)
    batch = []
    for j in range(n):
        world = World(kind,d,1000*number+j)
        rows, machines, ep = {}, {}, {}
        for a in ('live','rename') if training else ARMS:
            ask,bill = world.meter(a=='rename')
            weights = current.get(a)
            state,raw,stats,before = acquire(a,d,ask,world.seed,weights,
                                              save=a=='live' and not training)
            after = state['weights']
            if a in ('live','rename'):
                current[a] = after
            if a == 'live':
                last = raw
                if not training:
                    ep['cert'] = certify(world,state,before)
            bill['updates'] = len(stats['checkpoints']) if a!='frozen' else 0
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
            ep['unsigned'] = predict(world,machines['live'],words,False)
            ep['literal'] = 0
        assert rows['live'] == rows['rename']
        batch.append(dict(rows=rows,**ep))
    return batch,current,last


def evaluate(train,batch,cfg,price):
    totals, costs, depth, axes = Counter(), {}, [], []
    weights = unsigned = literal = 0
    for ep in batch:
        for a,row in ep['rows'].items():
            costs.setdefault(a,Counter()).update(row['bill'])
            totals[a] += row['answers'].count('+')
        unsigned += ep['unsigned'].count('+')
        literal += ep['literal']
        c = ep['cert']
        depth.append(c['depth'])
        axes.append(c['axis_depth'])
        weights += c['weight']
    for a in ('live','rename','frozen','source'):
        for ep in train:
            costs[a].update(ep['rows']['live']['bill'])
    for charge in costs.values():
        assert all(0<=charge[k]<=limit for k,limit in price['caps'].items())
    best = max(RIVALS,key=totals.get)
    values = dict(composition=totals['live']-literal,orientation=totals['live']-unsigned,
                  strict_depth=sum(t>=3 for t in depth),axis_depth=sum(t>=3 for t in axes),
                  weight_link=weights,transfer=totals['source']-totals['warm'],
                  learning=totals['live']-max(totals['direct'],totals['frozen']))
    checks = {a:values[a]>=v for a,v in cfg['criteria'].items()}
    def price_of(a):
        return dict(value=totals[a],costs=dict(costs[a]))
    return (dict(wins=totals,bills=costs,depth=depth,axes=axes,values=values,checks=checks,
                 unsigned=unsigned,best=best),
            dict(candidate=price_of('live'),baseline=price_of(best),signal=values['orientation'],
                 noise=0,uncertainty=0,valid=True))


def main(record):
    assert __debug__
    t = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,price,warm = preflight()
    if record:
        assert not (ROOT/'coframe_training.jsonl').exists()

    def write(kind,batch,packet):
        seal('coframe_'+kind+'.jsonl',b''.join(pack(e)+b'\n' for e in batch),record)
        seal('coframe_'+kind+'.holo',packet,record)

    train,seeds,raw = stream('training',*cfg['training'],dict(live=warm,rename=warm),warm,cfg)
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
    seal('coframe_capability.result.json',pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats,verdict=verdict)),record)
    seal('coframe_pairs.json',pack(dict(plan_sha256=digest(PLAN.read_bytes()),
         trials=['one-signed-observer-census'],rows=pairs)),record)
    print(verdict,'CPU',process_time()-t,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
