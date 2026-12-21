"""Gate the integrated loop, seal traces and replan from both sides of each update.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reflex.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive falsification and reuse with online Eigen updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from resource import getrusage, RUSAGE_SELF
from time import process_time
import json
import sys
import torch

from audit_vantage import ROOT, digest, pack, open_record
from audit_graft import seal
from afterword_proof import verify
from terminal_strategy import Chooser
from reflex import Eigen, acquire, encode, KIND, DIRECT
from reflex_service import World, closure, balanced, diagnose

GATE = ROOT.parents[3]/'_research/gates/compass-counterfactual/028.plan.json'
CAP = ROOT/'reflex_capability.plan.json'
BASE = ('live', 'rename', 'frozen', 'cold', 'head', 'lag') + DIRECT
RIVALS = DIRECT + tuple(a+'_balanced' for a in DIRECT+('live',))


def preflight():
    for path, pin in zip((GATE, CAP, ROOT/'REFLEX_TEST.md'), (
            '4d5a9e9691ca4012d5bcdbe356442d02ec05800a4b26222e3cc7f73bebaa2d77',
            '823bf5621185651ea2fa5b378a75a7f6e0841d1b7cc0fe4e3c786dfa6974ac02',
            '4f0429c35480d3a467610c1d3d0caf06d2a10c7a4d83b1136fdefc2f8f507ae5')):
        assert digest(path.read_bytes()) == pin
    price, cap = [json.loads(p.read_bytes()) for p in (GATE, CAP)]
    assert price['holdouts'] == cap['holdouts']
    verify('Reflex', '0e1fc0e4f8c87036cd158a9437e46991da58538de0e46afd6ae4f5ab9786d42f',
           2, 'split : f x \u2260 f y', 'split : f x = f y')
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(),
                       cap['packet022'], 'compass.protocol-language.v1')['slot']
    weights = open_record((ROOT/'protocol_strategy.holo').read_bytes(),
                          cap['packet027'], 'compass.terminal-strategy.v1')['fits'][0]['live']
    chooser = Chooser().double().eval()
    chooser.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in weights.items()})
    return price, cap, slot, chooser


def new_model(weights):
    m = Eigen()
    m.restore(weights)
    return m


def warmup(cfg, slot, initial, record):
    model, logs, bill = new_model(initial), [], Counter()
    for j in range(cfg['warm']):
        seed = cfg['warm_seed']*1000+j
        world = World('training', seed, slot)
        ask, cost = world.meter()
        out, _, _ = acquire(model, ask, 'live', seed)
        cost['updates'] = len(out['trace'])
        bill.update(cost)
        logs.append(dict(out=out, cost=cost))
    raw, _ = encode(model, [])
    seal('reflex_warm.holo', raw, record)
    seal('reflex_training.json', pack(dict(logs=logs, pin=digest(raw))), record)
    warm = open_record((ROOT/'reflex_warm.holo').read_bytes(), digest(raw), KIND)['weights']
    return warm, bill


def causal(world, seed, live, checkpoints):
    history = live['history']
    distance = world.distances()
    depths, links, cuts, strict = {}, [], {}, {}
    for j, row in enumerate(history[3:]):
        if row['witness']:
            d = distance[tuple(row['witness'])]
            strict[row['word']] = d
            if d == len(row['word']):
                depths[row['word']] = 1
    for j, row in enumerate(history[3:]):
        w = row['word']
        if not row['witness'] or j+1 == len(checkpoints):
            continue
        forks = {}
        for mode in ('token', 'update'):
            model = new_model(checkpoints[j+1 if mode == 'token' else j])
            ask, bill = world.meter()
            fork, _, _ = acquire(model, ask, 'live', seed,
                                 cut=w if mode == 'token' else None,
                                 skip=j if mode == 'update' else None,
                                 start=history[:j+4])
            bill['updates'] = len(fork['trace'])
            forks[mode] = dict(out=fork, bill=bill)
        cuts[w] = forks
        for child in history[j+4:]:
            v = child['word']
            if w not in child['parents'] or not child['witness']:
                continue
            a, b = child['witness']
            def missing(name):
                return all(t['column'][a] == t['column'][b]
                           for t in forks[name]['out']['history'])
            lost, update = missing('token'), missing('update')
            edge = w in depths and v in depths and lost
            links.append([w, v, lost, update, edge])
            if edge:
                depths[v] = max(depths[v], depths[w]+1)
    return dict(forks=cuts, links=links, shortest=strict, depths=depths,
                depth=max(depths.values(), default=0),
                weight=any(edge and upd for _, _, _, upd, edge in links))


def run_machine(kind, seed, slot, chooser, initial, warm, warm_cost):
    world = World(kind, seed, slot)
    rows, last = {}, None
    for mode in BASE:
        model = None if mode in DIRECT else new_model(initial if mode == 'cold' else warm)
        ask, cost = world.meter(mode == 'rename')
        out, checkpoints, raw = acquire(model, ask, mode, seed)
        cost['updates'] = sum(t[2] for t in out['trace'])
        if mode not in DIRECT+('cold',):
            cost.update(warm_cost)
        if mode == 'live':
            cert = causal(world, seed, out, checkpoints)
            cert['closure'] = closure(world, out['history'])
            last = raw
        if mode in DIRECT+('live',):
            alt, extra = world.meter()
            extra['permutation_steps'] = 0
            decoded = balanced(out['history'], alt)
            extra.update(cost)
            rows[mode+'_balanced'] = dict(out=out, cost=extra, diagnosis=decoded)
        decoded = diagnose(out['history'], chooser, ask)
        rows[mode] = dict(out=out, cost=cost, diagnosis=decoded)
    return dict(rows=rows, cert=cert), last


def evaluate(episodes, price, cfg, warm_cost):
    sums, bills = Counter(), {}
    for a in episodes[0]['rows']:
        total = Counter()
        for ep in episodes:
            row = ep['rows'][a]
            sums[a] += row['diagnosis']['wins']
            total.update(row['cost'])
        if a not in DIRECT+tuple(m+'_balanced' for m in DIRECT)+('cold',):
            total.subtract({k: (len(episodes)-1)*n for k, n in warm_cost.items()})
        bills[a] = total
    noise = sum(e['rows']['live'] != e['rows']['rename'] for e in episodes)
    valid = all(0 <= bill[k] <= cap for bill in bills.values() for k, cap in price['caps'].items())
    limits = cfg['per_family']
    best = max(RIVALS, key=sums.get)
    depths = [e['cert']['depth'] for e in episodes]
    affected = sum(e['cert']['weight'] for e in episodes)
    checks = dict(integrity=valid and not noise,
                  recurrence=sum(d >= limits['min_depth'] for d in depths) >= limits['min_devices'],
                  online=affected >= limits['min_weight_links'] and
                  sums['live']-max(sums[a] for a in ('frozen', 'head', 'lag')) >= limits['min_online_gain'],
                  transfer=sums['live']-sums['cold'] >= limits['min_warm_gain'])

    def entry(a):
        return dict(value=sums[a], costs={k: bills[a][k] for k in price['caps']})

    pair = dict(candidate=entry('live'), baseline=entry(best), noise=noise, uncertainty=0,
                signal=abs(sums['live']-sums['frozen']), valid=valid and noise == 0)
    return dict(sums=sums, bills=bills, best=best, checks=checks, depth=depths,
                weight_devices=affected), pair


def main(record):
    assert __debug__
    t = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    price, cfg, slot, chooser = preflight()
    if record:
        assert not (ROOT/'reflex_warm.holo').exists()
    torch.manual_seed(cfg['seed'])
    initial = Eigen().export()
    warm, cost = warmup(cfg, slot, initial, record)
    print('core tensors changed', sum(initial[k] != warm[k] for k in warm if k.startswith('core.')),
          'warm cost', cost, flush=True)
    stats, pairs = {}, {}
    for key in cfg['holdouts']:
        _, kind, num = key.split('_')
        episodes = []
        for j in range(cfg['devices']):
            ep, raw = run_machine(kind, int(num)*1000+j, slot, chooser, initial, warm, cost)
            episodes.append(ep)
            if j == 0 and raw:
                seal('reflex_'+kind+'.holo', raw, record)
        seal('reflex_'+kind+'.jsonl', b''.join(pack(e)+b'\n' for e in episodes), record)
        s, pair = evaluate(episodes, price, cfg, cost)
        stats[key], pairs[key] = s, pair
        print(key, s['sums'], s['depth'], s['weight_devices'], s['checks'], flush=True)
    integrity = all(s['checks']['integrity'] for s in stats.values())
    verdict = {k: integrity and all(s['checks'][k] for s in stats.values())
               for k in ('recurrence', 'online', 'transfer')}
    seal('reflex_capability.result.json', pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats, verdict=verdict)), record)
    seal('reflex_pairs.json', pack(dict(plan_sha256=digest(GATE.read_bytes()),
         trials=['recursive-eigen-census'], rows=pairs)), record)
    print(verdict, 'CPU', process_time()-t, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
