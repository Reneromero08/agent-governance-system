"""Diagnose the full joint equality partition through a one-bit reply interface.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_questions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choosing informative experiments to recover a measurement partition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from resource import RUSAGE_SELF, getrusage
from time import process_time
import json
import sys

from audit_closure import (ROOT, load, KIND as OLD, FULL, LOCAL, Bench, device, seal,
                           pack, digest, envelope, transition, open_record)
from protocol_service import carry
from questions import columns, fixed, plan, predict

GATE = ROOT.parents[3]/'_research/gates/compass-counterfactual/026.plan.json'
CAP = ROOT/'questions_capability.plan.json'
KIND = 'compass.questions.v1'
ARMS = ['live', 'rename', 'fixed', 'greedy', 'singleton', 'direct']


def inputs():
    for p, pin in zip([GATE, CAP, ROOT/'QUESTIONS_TEST.md'], [
            'd0556a24e7765dbe4fe64dc30b3b2c488992f9ba9d12a080fbdd08dca0b55526',
            'a4846d334f65204efa6f991c7bfb80711ee8671ec9344369854e6a267b2a6768',
            'cf199b1754aa1ef90289882f54349293c64e175e2a71c88c08449b6d34736c83']):
        assert digest(p.read_bytes()) == pin
    price, rules = [json.loads(p.read_bytes()) for p in (GATE, CAP)]
    assert price['holdouts'] == rules['holdouts']
    _, past, slot, parent = load()
    old = open_record((ROOT/'protocol_closure.holo').read_bytes(), rules['packet'], OLD)
    assert old['parent'] == past['l2']
    words = [FULL] + list(map(tuple, old['added'])) + LOCAL
    raw = (ROOT/'closure_acquisition.json').read_bytes()
    assert digest(raw) == rules['archive']
    return price, rules, words, json.loads(raw)['live'], slot, parent


def restore(words, archive, rename):
    tables = []
    for j, (_, trace) in enumerate(archive['receipts']):
        events = [e for e in archive['events'] if e['source'] == j]
        pos, values = 0, {}
        while pos < len(trace):
            w = tuple(map(int, trace[pos][:-1]))
            assert w in words and w not in values
            labels = list(range(16))
            for x, y in combinations(range(16), 2):
                code = trace[pos]
                assert tuple(map(int, code[:-1])) == w
                a, b = (91, 13) if rename else (1, 7)
                refs = [a, a if code[-1] == '?' else b]
                tags = carry(bytes(refs[::-1] if rename else refs))
                if tags[0] == tags[1]:
                    labels[y] = labels[x]
                pos += 1
            values[w] = tuple(labels)
            if len(values) >= 5 and events:
                for probe, reply in events.pop(0)['attempts']:
                    assert trace[pos] == ''.join(map(str, probe))+('?' if reply is None else str(reply))
                    pos += 1
        assert not events and pos == len(trace)
        tables.append(tuple(values[w] for w in words))
    assert len(tables) == 15 and len(set(t[0] for t in tables)) == 15
    return tuple(tables)


def synthesize(words, archive, rules, record):
    tables = restore(words, archive, False)
    programs, metadata = plan(tables)
    alt = restore(words, archive, True)
    renamed, check = plan(alt)
    noise = int((tables, programs, metadata) != (alt, renamed, check))
    metadata.update(source=tables, programs=programs, noise=noise)
    data = dict(parent=rules['packet'], policy=programs['live'])
    raw = envelope(KIND, data, [transition({}, data, 'project', 0)],
                   'predict the complete joint partition after binary comparisons')
    metadata['pin'] = digest(raw)
    seal('questions_fit.json', pack(metadata), record)
    seal('protocol_questions.holo', raw, record)
    receipt = open_record((ROOT/'protocol_questions.holo').read_bytes(), metadata['pin'], KIND)
    assert receipt == data
    programs['live'] = receipt['policy']
    programs['rename'] = renamed['live']
    print('source', metadata['live'], metadata['singleton'], len(metadata['cuts']),
          metadata['oracle'], flush=True)
    return programs, noise


def deploy(rack, parent, words, program, arm):
    b = Bench(rack, parent, arm == 'rename')
    path = []

    def ask(i, a, c):
        answer = int(b.ask(words[i], (dict.fromkeys(a, 1), dict.fromkeys(c, 1))) is not None)
        path.append([i, a, c, answer])
        return answer

    result = predict(program, ask, 5 if arm in ARMS[:3] else 14) if b.bound else None
    return dict(p=b.eye.calls, path=path, result=result, bill=b.bill)


@lru_cache(None)
def hindsight(tables):
    masks = [m for m, q in columns(tables)]
    return dict(cuts=masks, **fixed(masks))


def score(key, rules, price, words, programs, noise, slot, parent, stream):
    _, kind, seed = key.split('_')
    bills = {a: Counter() for a in ARMS}
    counts, five, hist, calls = ({a: Counter() for a in ARMS} for _ in range(4))
    oracles = []
    for cycle in range(rules['cycles']):
        targets = []
        for k in range(15):
            j = cycle*15+k
            rack = device(kind, int(seed), j, slot)
            rows = {a: deploy(rack, parent, words, programs[a], a) for a in ARMS}
            grader = Bench(rack, parent)
            assert grader.bound
            truth = tuple(tuple(grader.table(w)) for w in words)
            targets.append(truth)
            noise += rows['live'] != rows['rename']
            for a, row in rows.items():
                n = len(row['path'])
                correct = row['result'] == list(truth[0])
                counts[a]['right' if correct else 'miss' if row['result'] is None else 'wrong'] += 1
                five[a]['right'] += n <= 5 and correct
                hist[a][str(n)] += 1
                for i, x, y, _ in row['path']:
                    calls[a][str(i)+'/'+str(len(x))] += 1
                bills[a].update(row['bill'])
                bills[a]['depth'] = max(bills[a]['depth'], n)
            stream.append(pack([key, j, truth, rows])+b'\n')
        assert len(set(t[0] for t in targets)) == rules['per_family']['distinct_targets_per_cycle']
        oracles.append(hindsight(tuple(targets)))
    ceiling = sum(o['maximum'] for o in oracles)
    within = all(b[k] <= v for b in bills.values() for k, v in price['caps'].items())
    good = rules['per_family']['live']
    checks = dict(complete=five['live']['right'] == good, caps=within,
                  fixed=all(o['maximum'] <= rules['per_family']['oracle_fixed_max_per_cycle']
                            for o in oracles), rename=noise == 0)
    best = min(ARMS[3:], key=lambda a: (-counts[a]['right'], bills[a]['calls']))

    def entry(a):
        return dict(value=bills[a]['calls'], costs={k: bills[a][k] for k in price['caps']})

    pair = dict(candidate=entry('live'), baseline=entry(best), signal=counts['live']['right']-ceiling,
                noise=noise, valid=within and counts[best]['right'] == counts['live']['right'] == good,
                uncertainty=0)
    return dict(counts=counts, five=five, depth=hist, questions=calls, bills=bills, checks=checks,
                oracles=oracles, ceiling=ceiling, best=best), pair


def main(record):
    assert __debug__
    t = process_time()
    price, rules, words, archive, slot, parent = inputs()
    if record:
        assert not (ROOT/'questions_fit.json').exists()
    programs, noise = synthesize(words, archive, rules, record)
    print('planning CPU including controls and restoration', process_time()-t)
    stats, rows, stream = {}, {}, []
    for key in price['holdouts']:
        s, pair = score(key, rules, price, words, programs, noise, slot, parent, stream)
        stats[key], rows[key] = s, pair
        print(key, s['counts'], s['ceiling'], s['checks'], s['best'],
              pair['candidate']['value'], pair['baseline']['value'], flush=True)
    passed = all(all(s['checks'].values()) for s in stats.values())
    seal('questions_stream.jsonl', b''.join(stream), record)
    seal('questions_capability.result.json', pack(dict(plan_sha256=digest(CAP.read_bytes()),
         capability=passed, strata=stats)), record)
    seal('questions_pairs.json', pack(dict(plan_sha256=digest(GATE.read_bytes()),
         trials=['one-conditional-census'], rows=rows)), record)
    print('capability', passed, 'CPU', process_time()-t, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
