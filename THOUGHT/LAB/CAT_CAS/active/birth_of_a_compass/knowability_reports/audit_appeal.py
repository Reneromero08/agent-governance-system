"""Seal paired delayed feedback, source transfer and last-correction ablations.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
import json
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time
import torch

from audit_return_lens import (ROOT, setup, verify, digest, pack, seal, World, balanced,
                               diagnose, move_only)
from appeal import acquire, checkpoint, credit, revise, PAIR
from appeal_cuts import certify
from return_lens import acquire as direct, measured, DIRECT

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/030.plan.json'
CAP = ROOT/'appeal_capability.plan.json'
STREAM = ('live', 'rename', 'fixed', 'cyclic')
RESTART = ('learned', 'original')
TARGET = STREAM + RESTART + DIRECT + ('motion',)
RIVALS = tuple(b for a in TARGET[2:] for b in (a, a+'_balance'))


def preflight():
    for p, pin in zip((PLAN, CAP, ROOT/'APPEAL_TEST.md'), (
            '6706bf4427480a98fa331ebb99f9b0bea116f3c9b24951fbce132002e17757e1',
            '9f1a6aae60b8533007184bc922ff6d516937d82210ebb23d563a4ac61c7a14d0',
            '489dc4be0feddc2093ff39c752cb68a123e06c0906b370ba4c840f5d7c60c9f3')):
        assert digest(p.read_bytes()) == pin
    price, cfg = [json.loads(p.read_bytes()) for p in (PLAN, CAP)]
    assert price['holdouts'] == cfg['holdouts']
    _, _, slot, chooser, warm = setup()
    verify('Appeal', '3c5846fe535b59b1e7bb118e17df74e708c4bca2112a4a6bcc445881b733d05d',
           1, 'i \u2260 j \u2227 fits', 'i = j \u2227 fits')
    return price, cfg, slot, chooser, dict(weights=warm, utility=PAIR)


def play(world, slot, chooser, seed, arm, state, save):
    motion, negative = arm == 'motion', arm == 'rename'
    initial, ask, bill = measured(world, slot, motion, negative)
    bill['revisions'] = 0
    before, raw, after, meta = [], None, None, {}
    if motion:
        out, _, _ = move_only(None, ask, 'short', seed)
    elif arm in DIRECT:
        out, _, _ = direct(None, initial, ask, arm, seed)
    else:
        out, model, before = acquire(state, initial, ask, save=save)
        bill['updates'] = len(out['trace'])
    history = out['history']
    cost = bill.copy()
    d = diagnose(history, chooser, ask)
    if state is not None:
        utility = state['utility']
        counts = credit(history, d)
        labels = counts[1:]+counts[:1] if arm == 'cyclic' else counts
        revision, decision = utility, None
        if arm in ('live', 'rename', 'cyclic'):
            revision, decision = revise(utility, history[1:], labels)
        bill['revisions'] = int(decision is not None)
        cost['revisions'] = bill['revisions']
        raw, after = checkpoint(model, revision)
        meta = dict(utility=utility, incoming=digest(pack(state['weights'])),
                    outgoing=digest(pack(after['weights'])), counts=counts,
                    decision=decision, revised=revision, pin=digest(raw))
    return dict(out=out, bill=bill, d=d, **meta), cost, after, raw, before


def stream(kind, number, size, slot, chooser, seeds):
    train = kind == 'training'
    state = dict(seeds)
    if not train:
        state['learned'] = seeds['live']
        state['original'] = dict(seeds['live'], utility=PAIR)
    undo, batch = None, []
    for j in range(size):
        seed = 1000*number+j
        world, rows, episode = World(kind, seed, slot), {}, {}
        if undo is not None:
            state['undo'] = dict(state['live'], utility=undo)
        arms = STREAM if train else TARGET + (('undo',) if undo is not None else ())
        for a in arms:
            trial, cost, after, raw, before = play(world, slot, chooser, seed, a,
                                                  state.get(a), a == 'live' and not train)
            rows[a] = trial
            if a in STREAM:
                state[a] = after
            if a == 'live':
                final = raw
                if not train:
                    episode['cert'] = certify(world, slot, trial['out'], before)
            if not train and a != 'undo':
                _, alt, meter = measured(world, slot, a == 'motion', a == 'rename')
                result = balanced(trial['out']['history'], alt)
                meter.update(cost)
                rows[a+'_balance'] = dict(bill=meter, d=result)
        assert rows['live'] == rows['rename']
        if not train:
            assert rows['live_balance'] == rows['rename_balance']
            if 'undo' in rows:
                assert rows['live']['incoming'] == rows['undo']['incoming']
                assert rows['live']['out']['trace'][0][:2] == rows['undo']['out']['trace'][0][:2]
            undo = rows['live']['utility'] if rows['live']['decision'] else None
        batch.append(dict(rows=rows, **episode))
    return batch, state, final


def words(row):
    return [r['word'] for r in row['out']['history']]


def evaluate(train, batch, cfg, price):
    totals, bills, effects, depths, dependent = Counter(), {}, [], [], 0
    for j, ep in enumerate(batch):
        rows, cert = ep['rows'], ep['cert']
        depths.append(cert['depth'])
        dependent += int(cert['weight'])
        if 'undo' in rows:
            x, y = rows['live'], rows['undo']
            effects.append([j, words(x) != words(y), x['d']['wins']-y['d']['wins']])
        for a, row in rows.items():
            if a == 'undo':
                continue
            totals[a] += row['d']['wins']
            bills.setdefault(a, Counter()).update(row['bill'])
    for a, b in bills.items():
        origin = a.removesuffix('_balance')
        if origin in STREAM+RESTART:
            for ep in train:
                b.update(ep['rows']['live' if origin in RESTART else origin]['bill'])
        assert all(0 <= b[k] <= v for k, v in price['caps'].items())
    best = max(RIVALS, key=totals.get)
    values = dict(changed_and_better=sum(change and delta > 0 for _, change, delta in effects),
                  transfer=totals['learned']-totals['original'],
                  feedback=totals['live']-max(totals['fixed'], totals['cyclic']),
                  depth_two=sum(n >= 2 for n in depths), weight_link=dependent)
    checks = {k: values[k] >= threshold for k, threshold in cfg['criteria'].items()}

    def cost(a):
        return dict(value=totals[a], costs=dict(bills[a]))

    # Gate schema only accepts nonnegative benefit. Preserve the signed effect in values.
    pair = dict(candidate=cost('live'), baseline=cost(best), signal=max(0, values['feedback']),
                noise=0, valid=True, uncertainty=0)
    return dict(wins=totals, bills=bills, best=best, effects=effects, depths=depths,
                values=values, checks=checks), pair


def main(record):
    assert __debug__
    start = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    price, cfg, slot, chooser, warm = preflight()
    if record:
        assert not (ROOT/'appeal_training.jsonl').exists()

    def write(kind, batch, raw):
        seal('appeal_'+kind+'.jsonl', b''.join(pack(e)+b'\n' for e in batch), record)
        seal('appeal_'+kind+'.holo', raw, record)

    train, seeds, packet = stream('training', cfg['source'], cfg['training'], slot, chooser,
                                  {a: warm for a in STREAM})
    write('training', train, packet)
    stats, pairs = {}, {}
    for key in cfg['holdouts']:
        _, kind, number = key.split('_')
        batch, _, packet = stream(kind, int(number), cfg['devices'], slot, chooser, seeds)
        write(kind, batch, packet)
        s, pair = evaluate(train, batch, cfg, price)
        stats[key], pairs[key] = s, pair
        print(key, s['wins'], s['values'], s['effects'], flush=True)
    verdict = {k: all(s['checks'][k] for s in stats.values()) for k in cfg['criteria']}
    seal('appeal_capability.result.json', pack(dict(plan_sha256=digest(CAP.read_bytes()),
         strata=stats, verdict=verdict)), record)
    seal('appeal_pairs.json', pack(dict(plan_sha256=digest(PLAN.read_bytes()),
         trials=['one-delayed-credit-census'], rows=pairs)), record)
    print(verdict, 'CPU', process_time()-start, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
