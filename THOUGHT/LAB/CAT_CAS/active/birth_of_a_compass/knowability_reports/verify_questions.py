"""Check cycle-level predictions and the fixed ceiling by independent transcript enumeration.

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
from math import comb
from time import process_time
import json

from audit_questions import inputs, ROOT, CAP, GATE, digest, open_record, KIND
from verify_closure import instrument, read


def physical(kind, seed, j, slot, words):
    groups, secret, flip = instrument(kind, seed, j, slot)
    return tuple(tuple(next(min(g) for g in groups(w) if x in g)
                       for x in range(16)) for w in words), secret


@lru_cache(None)
def allcuts(tables):
    # Assign every preparation a tuple of fifteen histogram keys.
    found = set()
    for w in range(8):
        for n in (1, 2):
            keys = [tuple(tuple(sorted(t[w][i] for i in p)) for t in tables)
                    for p in combinations(range(16), n)]
            for u, v in combinations(keys, 2):
                mask = sum(1 << k for k in range(15) if u[k] != v[k])
                if mask not in (0, 32767):
                    found.add(min(mask, 32767-mask))
    return frozenset(found)


@lru_cache(None)
def ceiling(masks):
    # Encode a whole possible transcript in one integer per type.
    codes = [tuple((m >> j) & 1 for j in range(15)) for m in sorted(masks)]
    return max(len(set(zip(*cols))) for cols in combinations(codes, min(len(masks), 5)))


def verify():
    assert __debug__
    t = process_time()
    price, rules, words, _, slot, _ = inputs()
    fit = read('questions_fit.json')
    packet = open_record((ROOT/'protocol_questions.holo').read_bytes(), fit['pin'], KIND)
    assert packet == dict(parent=rules['packet'], policy=fit['programs']['live'])
    stats, pairs = read('questions_capability.result.json'), read('questions_pairs.json')
    assert stats['plan_sha256'] == digest(CAP.read_bytes())
    assert pairs['plan_sha256'] == digest(GATE.read_bytes())
    with (ROOT/'questions_stream.jsonl').open() as f:
        for key in price['holdouts']:
            _, kind, number = key.split('_')
            s = stats['strata'][key]
            counts, totals, five = Counter(), Counter(), Counter()
            bound = 0
            for j in range(120):
                if j % 15 == 0:
                    tables = []
                name, index, truth, rows = json.loads(next(f))
                assert (name, index) == (key, j)
                real, secret = physical(kind, int(number), j, slot, words)
                assert list(map(list, real)) == truth
                tables.append(real)
                assert rows['live'] == rows['rename']
                for a, row in rows.items():
                    node = fit['programs']['live' if a == 'rename' else a]
                    n = len(row['path'])
                    assert n <= (5 if a in ('live', 'fixed', 'rename') else 14)
                    assert sorted(row['p']) == [[i, k, 1+int(k == addr)]
                            for i, addr in enumerate(secret) for k in range(addr+1)]
                    p = len(row['p'])
                    letters, members = p, 8*p
                    for w, u, v, answer in row['path']:
                        assert node['q'] == [w, u, v]
                        assert u < v and 1 <= len(u) == len(v) <= 2
                        assert all(sorted(set(x)) == x for x in (u, v))
                        assert answer == (sorted(real[w][x] for x in u) != sorted(real[w][x] for x in v))
                        node = node['branches'][answer]
                        letters += len(words[w])
                        members += 4*len(u)
                    assert row['result'] == node.get('output')
                    assert row['bill']['calls'] == n+p and row['bill']['members'] == members
                    assert row['bill']['raw_letters'] == 6*letters
                    totals[a] += n+p
                    counts[a] += row['result'] == truth[0]
                    five[a] += n <= 5 and row['result'] == truth[0]
                if j % 15 == 14:
                    assert len({t[0] for t in tables}) == 15
                    fixed = s['oracles'][j//15]
                    masks = allcuts(tuple(tables))
                    assert masks == {min(m, 32767-m) for m in fixed['cuts']}
                    assert comb(len(masks), min(len(masks), 5)) == fixed['sets']
                    assert ceiling(masks) == fixed['maximum']
                    bound += fixed['maximum']
            for a in totals:
                assert totals[a] == s['bills'][a]['calls']
                assert counts[a] == s['counts'][a].get('right', 0)
                assert five[a] == s['five'][a]['right']
            pair = pairs['rows'][key]
            assert pair['signal'] == counts['live']-bound
            assert pair['candidate']['value'] == totals['live']
            assert pair['baseline']['value'] == totals[s['best']]
            print(key, 'verified all queries, partitions, calls and ceiling', bound)
        assert next(f, None) is None
    print('independent CPU', process_time()-t)


if __name__ == '__main__':
    verify()
