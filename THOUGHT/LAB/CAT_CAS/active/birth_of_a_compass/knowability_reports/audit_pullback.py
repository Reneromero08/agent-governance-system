"""Freeze conditional forecasts, carry native weights and replay all interventions.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from resource import getrusage, RUSAGE_SELF
from time import process_time
import json
import sys
import torch

from audit_return_lens import (ROOT, setup, verify, digest, pack, seal, World, balanced,
                               move_only, measured, new_model, acquire as previous)
from pullback import acquire, LEARN
from pullback_service import exchange, distinct_nodes, certify

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/031.plan.json'
CAP = ROOT/'pullback_capability.plan.json'
STREAM = ('live', 'rename', 'global', 'pair')
TARGET = LEARN + ('pair', 'motion', 'rotation', 'random', 'balance', 'direct')
RIVALS = tuple(b for a in TARGET[2:] for b in (a, a+'_balance'))


def preflight():
    for p, pin in zip((PLAN, CAP, ROOT/'PULLBACK_TEST.md'), (
            'b4f20765218dac3c8c3e738c45348b4f7fc12f833f287bf544f274f2705437b5',
            '118efe98d886684b40383f06df18d45bff89f81ea293ecccdb9d4f950ebe19c0',
            '34a64d0874b167a5e4eff75bf012607f38df9e2ff86104b04da322b26f915843')):
        assert digest(p.read_bytes()) == pin
    price, cfg = [json.loads(p.read_bytes()) for p in (PLAN, CAP)]
    assert price['holdouts'] == cfg['holdouts']
    _, _, slot, chooser, warm = setup()
    verify('Pullback', '51ed826e217c465967b386f61d032a6c1fddd2e9f6dc7596fb95df935f785da7',
           3, 'pool.filter mark).length :=', 'pool.filter mark).length + 1 :=')
    return price, cfg, slot, chooser, warm


def stream(kind, number, size, slot, chooser, seeds, warm):
    training = kind == 'training'
    states = dict(seeds, frozen=seeds['live'], source=seeds['live'], warm=warm)
    batch = []
    for j in range(size):
        seed = 1000*number+j
        world, rows, episode = World(kind, seed, slot), {}, {}
        for a in STREAM if training else TARGET:
            initial, ask, bill = measured(world, slot, a == 'motion', a == 'rename')
            weights = states.get(a)
            identity = {}
            if a == 'motion':
                out, _, _ = move_only(None, ask, 'short', seed)
            elif a in ('pair', 'rotation'):
                model = new_model(weights) if a == 'pair' else None
                out, _, raw = previous(model, initial, ask, 'reset' if model else a, seed)
                after = model.export() if model else None
            else:
                out, before, raw, after = acquire(weights, initial, ask, a, seed,
                                                  save=a == 'live' and not training)
            if weights is not None:
                identity = dict(incoming=digest(pack(weights)), outgoing=digest(pack(after)))
                bill['updates'] = len(out['trace']) if a != 'frozen' else 0
                if a in STREAM:
                    states[a] = after
                if a == 'live':
                    final = raw
                    if not training:
                        episode['cert'] = certify(world, slot, out, before)
            log = out['history']
            if not training:
                _, ask2, alt = measured(world, slot, a == 'motion', a == 'rename')
                direct = balanced(log, ask2)
                alt.update(bill)
                rows[a+'_balance'] = dict(bill=alt, d=direct)
            d = exchange(log, chooser, ask)
            rows[a] = dict(out=out, bill=bill, d=d, nodes=distinct_nodes(log,d), **identity)
        assert rows['live'] == rows['rename']
        if not training:
            assert rows['live_balance'] == rows['rename_balance']
        batch.append(dict(rows=rows, **episode))
    return batch, states, final


def evaluate(train, batch, cfg, price):
    totals, bills, depths, planning = Counter(), {}, [], Counter()
    dependent = substitutions = 0
    for ep in batch:
        rows, cert = ep['rows'], ep['cert']
        depths.append(cert['depth'])
        dependent += int(cert['weight'])
        substitutions += rows['live']['nodes']
        for a, row in rows.items():
            totals[a] += row['d']['wins']
            bills.setdefault(a, Counter()).update(row['bill'])
            for r in row.get('out',{}).get('history',[])[1:]:
                planning[a] += r.get('considered',0)
    for a, b in bills.items():
        origin = a.removesuffix('_balance')
        if origin in STREAM+('frozen','source'):
            for ep in train:
                row = ep['rows'][origin if origin in STREAM else 'live']
                b.update(row['bill'])
                planning[a] += sum(r.get('considered',0) for r in row['out']['history'])
        assert all(0 <= b[k] <= v for k, v in price['caps'].items())
    best = max(RIVALS, key=totals.get)
    values = dict(structural=totals['live']-totals['global'], transfer=totals['source']-totals['warm'],
                  learning=totals['live']-max(totals['direct'], totals['frozen']),
                  depth_three=sum(n >= 3 for n in depths), weight_link=dependent, exchange=substitutions)
    checks = {k: values[k] >= threshold for k, threshold in cfg['criteria'].items()}
    def cost(a):
        return dict(value=totals[a], costs=dict(bills[a]))
    pair = dict(candidate=cost('live'), baseline=cost(best), signal=max(0, values['structural']),
                noise=0, valid=True, uncertainty=0)
    return dict(wins=totals, bills=bills, best=best, depths=depths, planning=planning,
                values=values, checks=checks), pair


def main(record):
    assert __debug__
    start = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    price, cfg, slot, chooser, warm = preflight()
    if record:
        assert not (ROOT/'pullback_training.jsonl').exists()

    def write(kind, batch, raw):
        seal('pullback_'+kind+'.jsonl', b''.join(pack(e)+b'\n' for e in batch), record)
        seal('pullback_'+kind+'.holo', raw, record)

    train, seeds, packet = stream('training', cfg['source'], cfg['training'], slot, chooser,
                                  {a: warm for a in STREAM}, warm)
    write('training', train, packet)
    stats, pairs = {}, {}
    for key in cfg['holdouts']:
        _, kind, number = key.split('_')
        batch, _, packet = stream(kind, int(number), cfg['devices'], slot, chooser, seeds, warm)
        write(kind, batch, packet)
        s, pair = evaluate(train, batch, cfg, price)
        stats[key], pairs[key] = s, pair
        print(key, s['wins'], s['values'], s['depths'], flush=True)
    verdict = {k: all(s['checks'][k] for s in stats.values()) for k in cfg['criteria']}
    seal('pullback_capability.result.json', pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats, verdict=verdict)), record)
    seal('pullback_pairs.json', pack(dict(plan_sha256=digest(PLAN.read_bytes()),
         trials=['one-inferred-transport-census'], rows=pairs)), record)
    print(verdict, 'CPU', process_time()-start, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
