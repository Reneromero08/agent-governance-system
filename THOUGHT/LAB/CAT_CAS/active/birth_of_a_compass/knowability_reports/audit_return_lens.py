"""Run one continuous line per stratum and keep all diagnostic and intervention traces.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_return_lens.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning to change the measured loop when motion preserves a blind spot
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from resource import getrusage, RUSAGE_SELF
import json
import sys
from time import process_time
import torch

from audit_reflex import (ROOT, KIND, digest, pack, seal, open_record, preflight, verify,
                          new_model, World, balanced, diagnose)
from reflex import acquire as move_only
from return_lens import LEARN, DIRECT, acquire, measured
from lens_evidence import causal

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/029.plan.json'
CAP = ROOT/'orbit_capability.plan.json'
PROGRAMS = LEARN + DIRECT
RIVALS = ('motion', 'frozen', 'reset') + DIRECT + tuple(
    a+'_balance' for a in ('live', 'frozen', 'reset') + DIRECT)


def setup():
    for p, pin in zip((PLAN, CAP, ROOT/'RETURN_LENS_TEST.md'), (
            'a5224286553f4124b9394ac0323460e6c5c00de3d0ef091086904fbb61f39312',
            'a70d6477daced2c9cb79922abbd2d4fad1b8eb224634c150b6ab5991a3aa1e98',
            '34abddb6359dc440603eac165848921383dcddbe18738674ef72a9506816d8a8')):
        assert digest(p.read_bytes()) == pin
    price, cfg = [json.loads(p.read_bytes()) for p in (PLAN, CAP)]
    assert price['holdouts'] == cfg['holdouts']
    _, _, slot, chooser = preflight()
    verify('ReturnLens', '9856fae344d733ca10fa91b88d7d11c3055b3c74d260be6e9848ce272dec67c7',
           2, 'x k) := by', 'x (k+1)) := by')
    initial = open_record((ROOT/'reflex_warm.holo').read_bytes(), cfg['initial_checkpoint'], KIND)
    return price, cfg, slot, chooser, initial['weights']


def session(kind, seed, models, slot, chooser, warm):
    world = World(kind, seed, slot)
    rows = {}
    final = None
    for arm in PROGRAMS+('motion',):
        origin, ask, bill = measured(world, slot, arm == 'motion', arm == 'rename')
        if arm == 'motion':
            out, _, _ = move_only(None, ask, 'short', seed)
        else:
            if arm == 'reset':
                models[arm].restore(warm)
            out, states, raw = acquire(models.get(arm), origin, ask, arm, seed)
            bill['updates'] = sum(step[1] for step in out['trace'])
            if arm == 'live':
                final = raw
                cert = causal(world, slot, seed, out, states)
            _, alt, cost = measured(world, slot, False, arm == 'rename')
            d = balanced(out['history'], alt)
            cost.update(bill)
            rows[arm+'_balance'] = dict(d=d, bill=cost)
        d = diagnose(out['history'], chooser, ask)
        rows[arm] = dict(out=out, d=d, bill=bill)
    flat = len(set(rows['live']['out']['history'][0]['column'])) == 1
    if flat:
        assert rows['motion']['d']['wins'] == 0
    return dict(rows=rows, flat=flat, cert=cert), final


def evaluate(batch, cfg, price):
    totals, bills = Counter(), {}
    noise = 0
    for ep in batch:
        rows = ep['rows']
        noise += int(rows['live'] != rows['rename'] or rows['live_balance'] != rows['rename_balance'])
        for a, r in rows.items():
            totals[a] += r['d']['wins']
            bills.setdefault(a, Counter()).update(r['bill'])
    best = max(RIVALS, key=totals.get)
    flat = [e for e in batch if e['flat']]
    rescue = sum(e['rows']['live']['d']['wins'] > 0 and
                 any(r['witness'] for r in e['rows']['live']['out']['history']) for e in flat)
    signal = sum(e['rows']['live']['d']['wins']-e['rows']['motion']['d']['wins'] for e in flat)
    depth = [e['cert']['depth'] for e in batch]
    weights = sum(e['cert']['weight'] for e in batch)
    within = all(0 <= b[k] <= limit for b in bills.values() for k, limit in price['caps'].items())
    lim = cfg['per_family']
    num, den = lim['min_rescue_fraction']
    checks = dict(integrity=within and noise == 0,
                  escape=len(flat) >= lim['min_flat'] and den*rescue >= num*len(flat),
                  recurrence=sum(d >= 2 for d in depth) >= lim['min_linked_devices'],
                  update=weights >= lim['min_weight_devices'],
                  transfer=totals['live']-max(totals['frozen'], totals['reset']) >= lim['min_transfer_gain'])

    def cost(a):
        return dict(value=totals[a], costs={k: bills[a][k] for k in price['caps']})

    pair = dict(candidate=cost('live'), baseline=cost(best), signal=signal, noise=noise,
                valid=checks['integrity'], uncertainty=0)
    return dict(wins=totals, bills=bills, checks=checks, best=best, blind=len(flat),
                rescued=rescue, depths=depth, dependent=weights), pair


def main(record):
    assert __debug__
    t = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    price, cfg, slot, chooser, warm = setup()
    if record:
        assert not (ROOT/'lens_ring5.jsonl').exists()
    stats, pairs = {}, {}
    for key in price['holdouts']:
        _, kind, number = key.split('_')
        models = {a: new_model(warm) for a in LEARN}
        batch = []
        for j in range(cfg['devices']):
            ep, final = session(kind, int(number)*1000+j, models, slot, chooser, warm)
            batch.append(ep)
        seal('lens_'+kind+'.jsonl', b''.join(pack(e)+b'\n' for e in batch), record)
        seal('lens_'+kind+'.holo', final, record)
        s, pair = evaluate(batch, cfg, price)
        stats[key], pairs[key] = s, pair
        print(key, s['wins'], s['checks'], s['blind'], s['rescued'], s['depths'],
              s['dependent'], flush=True)
    good = all(s['checks']['integrity'] for s in stats.values())
    verdict = {a: good and all(s['checks'][a] for s in stats.values())
               for a in ('escape', 'recurrence', 'update', 'transfer')}
    seal('orbit_capability.result.json', pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats, verdict=verdict)), record)
    seal('lens_pairs.json', pack(dict(plan_sha256=digest(PLAN.read_bytes()),
         trials=['single-continuous-census'], rows=pairs)), record)
    print(verdict, 'CPU', process_time()-t, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
