"""Audit physical populations from cycle lists and solve ranks over the rationals.

FRAME: readout
OFF-FRAME: matching anonymous populations on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing self-generated distinctions across anonymous protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json

from audit_closure import ROOT, KIND, CAP, GATE, load, open_record, digest
from protocol_service import spectrum, inverse
from protocol_language import execute
from recursive_service import setup
from closure_service import PARTITIONS


def read(name):
    return json.loads((ROOT/name).read_bytes())


def instrument(kind, seed, j, slot):
    secret, flip, stock = setup(kind, seed, j)
    pattern = PARTITIONS[j % 15]
    letter = execute(slot, 'X', 'Y')

    @lru_cache(None)
    def cycles(i, power, bit):
        output = []
        for x, y in stock[pattern.index(pattern[i])]:
            if bit:
                x, y = inverse(x), inverse(y)
            actions = dict(X=x, Y=y, x=inverse(x), y=inverse(y))
            seq = range(len(x))
            for c in letter * power:
                seq = [actions[c][a] for a in seq]
            output.append(list(spectrum(seq)))
        return output

    @lru_cache(None)
    def labels(word):
        # Inversion preserves cycle lengths. Unused stations add constants.
        groups = {}
        for x in range(16):
            parts = [cycles(i, word.count(i), (x >> i) & 1) for i in set(word)]
            key = tuple(tuple(sorted(sum(rows, []))) for rows in zip(*parts))
            groups.setdefault(key, []).append(x)
        return tuple(tuple(g) for g in groups.values())

    for i in range(4):
        assert cycles(i, 1, 0) != cycles(i, 1, 1)
    return labels, secret, flip


@lru_cache(None)
def dimension(tables):
    rows = [[Fraction(int(i in group)) for i in range(16)]
            for partition in tables for group in partition]
    n = 0
    for i in range(16):
        pos = next((k for k in range(n, len(rows)) if rows[k][i]), None)
        if pos is None:
            continue
        rows[n], rows[pos] = rows[pos], rows[n]
        for k in range(n+1, len(rows)):
            if rows[k][i]:
                factor = rows[k][i] / rows[n][i]
                rows[k] = [a - b*factor for a, b in zip(rows[k], rows[n])]
        n += 1
    return n


def separates(table, v):
    return any(sum(v[x] for x in group) for group in table)


def expected(w):
    tests = [[int(i == a)-int(i == b) for i in range(16)]
             for a, b in combinations(range(16), 2)]
    tests.extend([(-1)**((i & m).bit_count()) for i in range(16)] for m in range(1, 16))
    return [next((k for k, t in enumerate(w, 1) if separates(t, v)), 0) for v in tests]


expected = lru_cache(None)(expected)


def verify():
    assert __debug__
    plan, rules, slot, _ = load()
    log = read('closure_acquisition.json')
    child = open_record((ROOT/'protocol_closure.holo').read_bytes(), log['pin'], KIND)
    assert child == dict(added=log['live']['added'], parent=rules['l2'])
    assert log['live'] == log['rename']
    single = [(i,) for i in range(4)]
    full = [(0, 1, 2, 3)]
    words = {'old': full+single, 'deleted': full+single}
    for a in ('live', 'rename', 'cold', 'shuffle'):
        additions = list(map(tuple, log[a]['added']))
        bank = ([] if a == 'cold' else full) + single
        words[a] = bank[:-4] + additions + single
        assert all(1 <= len(w) <= 4 and set(w) <= set(range(4)) for w in additions)
        assert len(set(words[a])) == len(words[a])
        for event in log[a]['events']:
            labels, _, flip = instrument('training', rules['source'], event['source'], slot)
            v = event['contrast']
            assert sum(v) == 0 and any(v)
            if a != 'shuffle':
                assert not any(separates(labels(w), v) for w in bank)
            for w, answer in event['attempts']:
                assert answer == (flip if separates(labels(tuple(w)), v) else None)
            if answer is not None:
                bank.append(tuple(w))
        assert bank[5 if a != 'cold' else 4:] == additions
    for a, order in [('large', (4, 3, 2, 1)), ('small', (1, 2, 3, 4))]:
        words[a] = [w for k in order for w in combinations(range(4), k)]
    report = read('closure_capability.result.json')
    pairs = read('closure_pairs.json')
    assert pairs['plan_sha256'] == digest(GATE.read_bytes())
    assert report['plan_sha256'] == digest(CAP.read_bytes())
    with (ROOT/'closure_stream.jsonl').open() as f:
        for key in plan['holdouts']:
            _, kind, seed = key.split('_')
            counts, hits = Counter(), Counter()
            calls = Counter({a: log[a]['bill']['calls'] if a in log else 0 for a in words})
            for j in range(120):
                name, index, data = json.loads(next(f))
                assert (name, index) == (key, j)
                labels, secret, flip = instrument(kind, int(seed), j, slot)
                assert data['live'] == data['rename'] and data['deleted'] == data['old']
                for a, panel in words.items():
                    row = data[a]
                    assert sorted(row['p']) == [[i, k, 1+int(k == addr)]
                            for i, addr in enumerate(secret) for k in range(addr+1)]
                    tables = tuple(map(labels, panel))
                    assert dimension(tables) == row['rank']
                    stops = expected(tables)
                    assert row['stops'] == [[k, flip if k else None] for k in stops]
                    cost = len(row['p']) + sum(k or len(panel) for k in stops)
                    assert cost == row['bill']['calls']
                    calls[a] += cost
                    counts[a] += row['rank'] == 16 and all(stops)
                    hits[a] += sum(map(bool, stops))
            stats = report['strata'][key]
            assert dict(counts) == stats['counts'] and dict(hits) == stats['correct']
            assert all(calls[a] == stats['bills'][a]['calls'] for a in words)
            paired = pairs['rows'][key]
            assert calls['live'] == paired['candidate']['value']
            assert calls[stats['best']] == paired['baseline']['value']
            assert counts['live']-counts['old'] == paired['signal']
            print(key, 'verified ranks, flips, first splits, calls')
        assert next(f, None) is None


if __name__ == '__main__':
    verify()
