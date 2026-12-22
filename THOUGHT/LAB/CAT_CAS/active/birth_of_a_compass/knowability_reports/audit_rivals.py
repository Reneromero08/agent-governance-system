"""Compare interventions selected from rival signed models with direct pressure.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_rivals.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating signed countermodels from ambiguous experiments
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
from rival_depth import certify
from rivals import acquire, NEURAL

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/033.plan.json'
CAP = ROOT/'rivals_capability.plan.json'
DIRECT = ('direct','short','newest','uniform')
STREAM = ('live','rename','gap','coverage','cyclic')
ARMS = NEURAL + ('equal',) + DIRECT
RIVALS = ARMS[2:]


def preflight():
    for path,key in zip((PLAN,CAP,ROOT/'RIVALS_TEST.md'),(
            'a7c899dc8f68f72563892126989b0b1845afe31656458d942c2e0d5095e16c9e',
            'b33e3e27c801a9fbedd89bfd67afc778d2a40339db4585d140823b6f20a5ac52',
            'aa69405eda84c947b9e70565db29ac3ec39930f572e6c96a40e451e11f5bc7cb')):
        assert digest(path.read_bytes())==key
    cfg,price = [json.loads(p.read_bytes()) for p in (CAP,PLAN)]
    assert cfg['holdouts']==price['holdouts']
    _,_,warm = signed_rules()
    verify('CoframeParity','811e17b609deb47304a5844e44e6a99db097c0c5c76324c2b7088b624f4e0df1',
           2,'tag mask w = true','tag mask w = false')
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
            run = baseline if a in DIRECT else acquire
            state,raw,stats,before = run(a,d,ask,world.seed,weights,save=a=='live' and not training)
            after = state['weights']
            if a in STREAM:
                current[a] = after
            if a == 'live':
                last = raw
                if not training:
                    ep['cert'] = certify(world,state,before)
            bill['updates'] = stats.get('updates',0)
            log = state['history']
            machines[a] = state['machine']
            rows[a] = dict(log=compact(log),pin=digest(raw),bill=bill,
                           incoming=digest(pack(weights)),outgoing=digest(pack(after)),**stats)
            assert len(log) <= 1+(3*d+1)//2
        for a,row in rows.items():
            challenges = [r['proposal']['challenge'] for r in row['log'] if r.get('settled')]
            assert predict(world,machines[a],challenges,True)=='+'*len(challenges)
        if not training:
            words = interventions(world.seed,d,cfg['tests'])
            ep['test_pin'] = digest(pack(words))
            for a, machine in machines.items():
                assert not set(words).intersection(r['word'] for r in rows[a]['log'])
                rows[a]['answers'] = predict(world,machine,words,True)
                assert 'x' not in rows[a]['answers']
        assert rows['live'] == rows['rename']
        batch.append(dict(rows=rows,**ep))
    return batch,current,last


def evaluate(train,batch,cfg,price):
    totals, costs, depth, axes = Counter(), {}, [], []
    weights = resolved = recursive = 0
    for ep in batch:
        for a,row in ep['rows'].items():
            costs.setdefault(a,Counter()).update(row['bill'])
            totals[a] += row['answers'].count('+')
        log = ep['rows']['live']['log']
        wins = {i:r['proposal']['challenge'] for i,r in enumerate(log) if r.get('settled')}
        resolved += len(wins)
        recursive += any(log[i]['parent'] in wins and wins[log[i]['parent']]!=q
                         for i,q in wins.items())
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
    values = dict(resolved=resolved,recursive=recursive,intervention=totals['live']-totals['gap'],
                  strict_depth=sum(t>=3 for t in depth),axis_depth=sum(t>=3 for t in axes),
                  weight_link=weights,transfer=totals['source']-totals['warm'],
                  learning=totals['live']-max(totals['equal'],totals['cyclic'],totals['frozen']))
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
        assert not (ROOT/'rivals_training.jsonl').exists()

    def write(kind,batch,packet):
        seal('rivals_'+kind+'.jsonl',b''.join(pack(e)+b'\n' for e in batch),record)
        wrapper = dict(research_gate='diagnostic signed countermodel checkpoint only',
                       holo=json.loads(packet))
        assert pack(wrapper['holo'])==packet
        seal('rivals_'+kind+'.packet.json',pack(wrapper),record)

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
    seal('rivals_capability.result.json',pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats,verdict=verdict)),record)
    seal('rivals_pairs.json',pack(dict(plan_sha256=digest(PLAN.read_bytes()),
         trials=['one-rival-census'],rows=pairs)),record)
    print(verdict,'CPU',process_time()-t,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
