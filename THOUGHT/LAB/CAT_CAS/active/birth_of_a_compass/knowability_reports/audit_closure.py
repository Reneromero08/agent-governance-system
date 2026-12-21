"""Record one acquisition and a paired anonymous transfer census.

FRAME: readout
OFF-FRAME: matching anonymous populations on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing self-generated distinctions across anonymous protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from collections import Counter
from functools import lru_cache
from resource import getrusage, RUSAGE_SELF
from time import process_time
import sys

from audit_vantage import ROOT, digest, pack, envelope, transition, open_record
from audit_graft import seal
from closure import FULL, LOCAL, fit, populations
from closure_service import Bench, SUBSETS, device, split, WORK

GATE = ROOT.parents[3]/'_research/gates/compass-counterfactual/025.plan.json'
CAP = ROOT/'closure_capability.plan.json'
KIND = 'compass.closure.v1'
TRAIN = ('live', 'rename', 'shuffle', 'cold')
DIRECT = ('large', 'small')
ARMS = TRAIN + ('old', 'deleted') + DIRECT


def load():
    for path, pin in zip([GATE, CAP, ROOT/'CLOSURE_TEST.md'], [
            '4bd40cdbd13a01189602869155138e5b5394a550493b9c4391567c1ad7e8cc25',
            '268f2ae826a7cbf2a0002d2a0e14829d22b8e286fc92226709f947fd04baadb1',
            '1b74bdfe8810b31625454b6a7cc7699ad305ce6dfb83fc8fc2490bdea235e583']):
        assert digest(path.read_bytes()) == pin
    plan, rules = [json.loads(p.read_bytes()) for p in (GATE, CAP)]
    assert plan['holdouts'] == rules['holdouts']
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(),
                       rules['l1'], 'compass.protocol-language.v1')['slot']
    parent = open_record((ROOT/'protocol_induction.holo').read_bytes(),
                         rules['l2'], 'compass.protocol-induction.v1')
    assert parent['parent'] == rules['l1']
    return plan, rules, slot, parent['operation']


def train(slot, parent, rules, record):
    logs = {}
    for mode in TRAIN:
        eyes = [Bench(device('training', rules['source'], j, slot),
                      None if mode == 'cold' else parent, mode == 'rename', True)
                for j in range(15)]
        assert all(b.bound for b in eyes)
        new, events, done = fit([b.ask for b in eyes], rules, mode)
        valid = []
        history = ([] if mode == 'cold' else [FULL]) + LOCAL
        for event in events:
            b = eyes[event['source']]
            pair = populations(event['contrast'])
            old = any(split(b.table(w), pair) for w in history)
            w, answer = event['attempts'][-1]
            valid.append(not old and answer is not None and split(b.table(tuple(w)), pair))
            if answer is not None:
                history.append(tuple(w))
        bill = sum((b.bill for b in eyes), Counter())
        bill['added'] = len(new)
        logs[mode] = dict(added=new, done=done, events=events, valid=valid, bill=bill,
                          receipts=[[b.eye.calls, b.trace] for b in eyes])
    data = dict(parent=rules['l2'], added=logs['live']['added'])
    raw = envelope(KIND, data, [transition({}, data, 'project', 0)],
                   'execute additional bound station compositions')
    logs['pin'] = digest(raw)
    seal('closure_acquisition.json', pack(logs), record)
    seal('protocol_closure.holo', raw, record)
    child = open_record((ROOT/'protocol_closure.holo').read_bytes(), logs['pin'], KIND)
    assert child == data
    return logs, child


def panels(logs, child):
    out = {'large': sorted(SUBSETS, key=lambda w: -len(w)), 'small': SUBSETS,
           'old': [FULL] + LOCAL}
    for arm in TRAIN + ('deleted',):
        packet = dict(child, added=[]) if arm == 'deleted' else (
            child if arm == 'live' else logs[arm])
        out[arm] = ([] if arm == 'cold' else [FULL]) + list(map(tuple, packet['added'])) + LOCAL
    return out


@lru_cache(None)
def rank(tables):
    basis = {}
    for labels in tables:
        for value in set(labels):
            row = [int(x == value) for x in labels]
            for i in range(16):
                if not row[i]:
                    continue
                if i not in basis:
                    basis[i] = row
                    if len(basis) == 16:
                        return 16
                    break
                pivot = basis[i]
                row = [x*pivot[i] - row[i]*y for x, y in zip(row, pivot)]
    return len(basis)


def score(key, slot, parent, logs, menus, plan, rules, stream):
    _, kind, number = key.split('_')
    goal = rules['per_family']
    totals = {a: Counter(logs[a]['bill'] if a in TRAIN else {}) for a in ARMS}
    count = {a: 0 for a in ARMS}
    correct = {a: 0 for a in ARMS}
    hist = {a: Counter() for a in ARMS}
    noise = int(logs['live'] != logs['rename'])
    identical = True
    for j in range(goal['racks']):
        rack = device(kind, int(number), j, slot)
        row = {}
        for a in ARMS:
            b = Bench(rack, None if a in DIRECT + ('cold',) else parent, a == 'rename')
            words = menus[a]
            entry = row[a] = b.play(words)
            r = entry['rank'] = rank(tuple(tuple(b.table(w)) for w in words))
            hist[a][str(r)] += 1
            hits = sum(k > 0 for k, _ in entry['stops'])
            correct[a] += hits
            count[a] += r == 16 and hits == len(WORK)
            totals[a].update(b.bill)
        noise += row['live'] != row['rename']
        identical &= row['old'] == row['deleted']
        stream.append(pack([key, j, row])+b'\n')
    within = all(v[k] <= cap for v in totals.values() for k, cap in plan['caps'].items())
    best = min(DIRECT + ('cold',), key=lambda a: (-count[a], totals[a]['calls']))
    signal = count['live'] - count['deleted']
    checks = dict(full=count['live'] == goal['full'], old=signal >= goal['min_l2_incomplete'],
                  deletion=identical, rename=noise == goal['negative_disagreements'], caps=within)
    def price(a):
        return dict(value=totals[a]['calls'], costs={k: totals[a][k] for k in plan['caps']})
    paired = dict(candidate=price('live'), baseline=price(best), noise=noise, signal=signal,
                  uncertainty=0, valid=all(checks.values()) and count[best] == goal['full'])
    return dict(counts=count, correct=correct, ranks=hist, bills=totals, best=best, checks=checks), paired


def main(record):
    assert __debug__
    start = process_time()
    plan, rules, slot, parent = load()
    if record:
        assert not (ROOT/'closure_acquisition.json').exists()
    logs, child = train(slot, parent, rules, record)
    menus = panels(logs, child)
    print('fit', process_time()-start, [(a, logs[a]['done'], logs[a]['added'],
          logs[a]['bill']) for a in TRAIN], flush=True)
    strata, prices, stream = {}, {}, []
    for key in rules['holdouts']:
        stats, prices[key] = score(key, slot, parent, logs, menus, plan, rules, stream)
        strata[key] = stats
        print(key, stats['counts'], stats['checks'], stats['best'],
              prices[key]['candidate']['value'], prices[key]['baseline']['value'], flush=True)
    fit_ok = logs['live']['done'] and bool(child['added']) and all(logs['live']['valid'])
    expansion = fit_ok and all(all(s['checks'].values()) for s in strata.values())
    def lost(arm, limit):
        return all(s['counts']['live'] - s['counts'][arm] >= rules['per_family'][limit]
                   for s in strata.values())
    mediation = expansion and lost('shuffle', 'min_sham_losses')
    necessity = mediation and lost('cold', 'min_cold_losses')
    result = dict(plan_sha256=digest(CAP.read_bytes()), strata=strata, fit=fit_ok,
                  expansion=expansion, mediation=mediation, necessity=necessity)
    seal('closure_stream.jsonl', b''.join(stream), record)
    seal('closure_capability.result.json', pack(result), record)
    seal('closure_pairs.json', pack(dict(plan_sha256=digest(GATE.read_bytes()),
                                        trials=['single-closure-census'], rows=prices)), record)
    print(expansion, mediation, necessity, 'CPU', process_time()-start,
          'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
