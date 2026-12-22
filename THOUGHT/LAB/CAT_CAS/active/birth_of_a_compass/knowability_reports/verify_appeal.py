"""Reconstruct transcript erasures, partition features, projections and transfer.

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
from itertools import permutations
import json
from random import Random
from time import process_time

from audit_appeal import ROOT, CAP, PLAN, pack, digest, STREAM, TARGET, RIVALS
from appeal import KIND, PAIR
from verify_return_lens import Test, open_record, execute, inverse
from protocol_service import rings


class Target(Test):
    def grade(self, rows, cert):
        # 029 had only one decoder on the moving bank. Both now share
        # exactly the same acquisition, whose initial prefix must be empty.
        assert 'motion_balance' in rows and 'motion' in rows
        for arm, row in rows.items():
            if 'out' in row:
                assert (row['out']['history'][0]['word'] == '') == (arm == 'motion')
        return super().grade(rows, cert)

    def history(self, bank, moving=False):
        return super().history(bank, moving or bank[0]['word'] == '')


class Source(Test):
    def __init__(self, seed, slot):
        rng = Random(seed)
        x, y = rings(rng, 30, 3), rings(rng, 30, 3)
        self.n = 30
        self.bank = dict(X=x, Y=y, x=inverse(x), y=inverse(y))
        self.origin = execute(slot, 'X', 'Y')

    def links(self, history, cert):
        assert cert is None


def check_features(log, w):
    old = [0]*len(log[0]['column'])
    for i, row in enumerate(log):
        new = [2*k+int(b) for k, b in zip(old, row['column'])]
        if i:
            c, f = Counter(old), Counter(new)
            split = {k for k in c if 2*k in f and 2*k+1 in f}
            unresolved = sum(n for n in c.values() if n > 1)
            m = sum(int(x) for x in row['column'])
            phi = [row['gain'], len(split)/sum(n > 1 for n in c.values()),
                   sum(k in split for k in old)/unresolved,
                   (sum(n == 1 for n in f.values())-sum(n == 1 for n in c.values()))/unresolved,
                   2*min(m, len(old)-m)/len(old)]
            assert phi == row['phi']
            assert row['target'] == max(0, min(1, sum(a*b for a, b in zip(w, phi))))
        old = new


def check_revision(arm, trial, incoming, w):
    assert trial['incoming'] == incoming and trial['utility'] == w
    log = trial['out']['history']
    check_features(log, w)
    seen = Counter()
    for i, path in enumerate(trial['d']['paths']):
        alive = set(range(len(trial['d']['paths'])))
        possible = {k: {j for j in alive if log[k]['column'][j] == b} for k, b in path}
        if alive.intersection(*possible.values()) != {i}:
            continue
        for k in possible:
            if len(alive.intersection(*(g for t, g in possible.items() if t != k))) > 1:
                seen[k] += 1
    counts = [seen[k] for k in range(1, len(log))]
    assert counts == trial['counts']
    if arm == 'cyclic':
        counts = counts[1:]+counts[:1]
    options = []
    if arm in ('live', 'rename', 'cyclic'):
        for i, j in permutations(range(1, len(log)), 2):
            diff = [a-b for a, b in zip(log[i]['phi'], log[j]['phi'])]
            score = sum(a*b for a, b in zip(diff, w))
            advantage = counts[i-1]-counts[j-1]
            if advantage > 0 and any(diff) and score <= 0:
                options.append((-score, advantage, -i, -j, diff))
    assert trial['bill']['revisions'] == int(bool(options))
    assert trial['bill']['updates'] == len(log)-1
    if not options:
        assert trial['decision'] is None and trial['revised'] == w
    else:
        deficit, _, a, b, d = max(options)
        assert trial['decision'] == dict(margin=-deficit, preferred=-a, demoted=-b)
        move = (.125+deficit)/sum(x*x for x in d)
        assert trial['revised'] == [u+x*move for u, x in zip(w, d)]
    return trial['outgoing'], trial['revised']


def read(kind, n):
    lines = (ROOT/('appeal_'+kind+'.jsonl')).read_bytes().splitlines()
    assert len(lines) == n
    eps = [json.loads(x) for x in lines]
    end = eps[-1]['rows']['live']
    state = open_record((ROOT/('appeal_'+kind+'.holo')).read_bytes(), end['pin'], KIND)
    assert digest(pack(state['weights'])) == end['outgoing'] and state['utility'] == end['revised']
    return eps


def verify():
    assert __debug__
    t = process_time()
    cfg, cap, pairs = [json.loads(p.read_bytes()) for p in
                       (CAP, ROOT/'appeal_capability.result.json', ROOT/'appeal_pairs.json')]
    assert cap['plan_sha256'] == digest(CAP.read_bytes())
    assert pairs['plan_sha256'] == digest(PLAN.read_bytes())
    old = json.loads((ROOT/'reflex_capability.plan.json').read_bytes())
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(), old['packet022'],
                       'compass.protocol-language.v1')['slot']
    pin = json.loads((ROOT/'orbit_capability.plan.json').read_bytes())['initial_checkpoint']
    warm = open_record((ROOT/'reflex_warm.holo').read_bytes(), pin, 'compass.reflex.v1')
    source = {a: (digest(pack(warm['weights'])), PAIR) for a in STREAM}
    costs = {a: Counter() for a in STREAM}
    for j, ep in enumerate(read('training', cfg['training'])):
        rows = ep['rows']
        Source(1000*cfg['source']+j, slot).grade(rows, None)
        for a in STREAM:
            source[a] = check_revision(a, rows[a], *source[a])
            costs[a].update(rows[a]['bill'])
    for key in cfg['holdouts']:
        _, kind, seed = key.split('_')
        totals, bills, prev = Counter(), {}, None
        states = dict(source, learned=source['live'], original=(source['live'][0], PAIR))
        depths, effects, weights = [], [], 0
        for j, ep in enumerate(read(kind, cfg['devices'])):
            rows, cert = ep['rows'], ep['cert']
            test = Target(kind, 1000*int(seed)+j, slot)
            hits = test.grade(rows, cert)
            assert rows['rename_balance'] == rows['live_balance']
            if prev and prev['decision']:
                check_revision('undo', rows['undo'], prev['outgoing'], prev['utility'])
                words = lambda a: [r['word'] for r in rows[a]['out']['history']]
                assert words('live')[:2] == words('undo')[:2]
                effects.append([j, words('live') != words('undo'), hits['live']-hits.pop('undo')])
            assert set(hits) == set(TARGET) | {a+'_balance' for a in TARGET}
            totals.update(hits)
            prev = rows['live']
            for a in hits:
                base = a.removesuffix('_balance')
                setup = costs.get(base, costs['live'] if base in ('learned','original') else {})
                bills.setdefault(a, Counter(setup)).update(rows[a]['bill'])
                if a in states:
                    end = check_revision(a, rows[a], *states[a])
                    if a in STREAM:
                        states[a] = end
            for group in cert['forks'].values():
                for f in group.values():
                    check_features(f['out']['history'], prev['utility'])
            depths.append(cert['depth'])
            weights += cert['weight']
        s = cap['strata'][key]
        assert s['wins'] == dict(totals) and s['bills'] == bills
        assert s['depths'] == depths and s['effects'] == effects
        diff = totals['live']-max(totals['fixed'],totals['cyclic'])
        assert s['values'] == dict(transfer=totals['learned']-totals['original'],
             changed_and_better=sum(c and x>0 for _,c,x in effects), feedback=diff,
             weight_link=weights, depth_two=sum(d>=2 for d in depths))
        p = pairs['rows'][key]
        assert p['signal'] == max(0,diff) and p['noise'] == 0 and p['valid']
        assert s['best'] == max(RIVALS, key=totals.get)
        for side, arm in [('baseline',s['best']), ('candidate','live')]:
            assert p[side] == dict(costs=bills[arm],value=totals[arm])
        for a, v in cfg['criteria'].items():
            assert s['checks'][a] == (s['values'][a] >= v)
        print(key, 'verified decisions, challenges, restarts, depth and costs')
    assert cap['verdict'] == {k: all(row['checks'][k] for row in cap['strata'].values())
                              for k in cfg['criteria']}
    print('independent verification CPU',process_time()-t)


if __name__ == '__main__':
    verify()
