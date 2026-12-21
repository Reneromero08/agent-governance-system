"""Rebuild return cycles, the raw edit frontier, interventions and costs independently.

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
from functools import lru_cache
from itertools import combinations
from random import Random
from time import process_time
import json

from audit_return_lens import ROOT, PLAN, CAP, KIND, digest, open_record, RIVALS
from protocol_service import maps, inverse
from protocol_language import execute


def next_word(w, a):
    s = w[1:]+w[:1] if a == '@' else a+w
    while True:
        old = s
        for c in 'XYxy':
            s = s.replace(c+c.swapcase(), '')
        if s == old:
            return s


class Test:
    def __init__(self, kind, seed, slot):
        x, y = maps(kind, Random(seed))
        self.n = len(x)
        self.bank = dict(X=x, Y=y, x=inverse(x), y=inverse(y))
        assert all(sorted(v) == list(range(self.n)) for v in self.bank.values())
        self.origin = execute(slot, 'X', 'Y')

    @lru_cache(maxsize=4096)
    def mapping(self, w):
        dest = list(range(self.n))
        for a in reversed(w):
            dest = [dest[x] for x in self.bank[a]]
        return dest

    @lru_cache(maxsize=4096)
    def sizes(self, w):
        edge = self.mapping(w)
        result = []
        for i in range(self.n):
            j, n = edge[i], 1
            while j != i:
                j, n = edge[j], n+1
            result.append(n)
        return result

    def measure(self, w, moving):
        sizes = self.sizes(self.origin if moving else w)
        if moving:
            sizes = [sizes[i] for i in self.mapping(w)]
        bit = ''.join(str(k % 2) for k in sizes)
        cost = [k*len(self.origin)+2*len(w) if moving else k*len(w) for k in sizes]
        return bit, cost

    def history(self, bank, moving=False):
        assert len(bank) <= 11
        assert bank[0]['word'] == ('' if moving else self.origin)
        depths, costs = {}, []
        ties = list(combinations(range(self.n), 2))
        for i, r in enumerate(bank):
            w = r['word']
            bits, cost = self.measure(w, moving)
            costs.append(cost)
            assert bits == r['column']
            if i and not moving:
                a = r['edit']
                parent, = r['parents']
                assert next_word(parent, a) == w and 0 < len(w) <= 16
                assert r['level'] == depths[parent]+1
                if a == '@':
                    assert len(set(bits)) == 2
                    shift = self.bank[parent[0]]
                    assert self.sizes(parent) == [self.sizes(w)[x] for x in shift]
            depths[w] = r.get('level', 0)
            lost = [(a, b) for a, b in ties if bits[a] != bits[b]]
            assert r['witness'] == (list(lost[0]) if lost and i else [])
            assert r['gain'] == (len(lost)/max(1, len(ties)) if i else 0)
            ties = [(a, b) for a, b in ties if bits[a] == bits[b]]
        return ties, costs

    def shortest(self, history):
        target = {r['word']: r['witness'] for r in history if r['witness']}
        layer, seen, distances = {self.origin}, set(), {}
        for depth in range(11):
            if len(seen)+len(layer) > 100000:
                raise ValueError('independent edit frontier cap')
            for u in sorted(layer):
                lengths = self.sizes(u)
                for w, (i, j) in target.items():
                    if (lengths[i]+lengths[j]) % 2:
                        distances.setdefault(w, depth)
            if len(distances) == len(target):
                break
            seen.update(layer)
            layer = {next_word(w, a) for w in layer for a in 'xyXY@'} - seen
            layer = {w for w in layer if 0 < len(w) <= 16}
        return distances

    def links(self, history, cert):
        minima = self.shortest(history)
        assert minima == cert['minima']
        depth = {r['word']: 1 for r in history if r.get('level') == minima.get(r['word'], -1)}
        edges = []
        for i, row in enumerate(history):
            w = row['word']
            children = [r for r in history[i+1:] if row['witness'] and
                        r['witness'] and r['parents'] == [w]]
            if not children:
                continue
            remaining = {}
            for mode, trial in cert['forks'][w].items():
                fork = trial['out']['history']
                assert fork[:i+1] == history[:i+1]
                remaining[mode], _ = self.history(fork)
                if mode == 'operand':
                    for r in fork[i+1:]:
                        assert r['parents'] != [w]
                        if r['word'] == w:
                            assert r['repurchase']
                            break
            for child in children:
                v = child['word']
                pair = tuple(child['witness'])
                lost = pair in remaining['operand']
                edge = lost and w in depth and v in depth
                edges.append([w, v, lost, pair in remaining['weight'], edge])
                if edge:
                    depth[v] = max(depth[v], depth[w]+1)
        assert edges == cert['links'] and depth == cert['depths']
        assert max(depth.values(), default=0) == cert['depth']
        assert cert['weight'] == any(e[-1] and e[-2] for e in edges)

    def grade(self, rows, cert):
        hits = {}
        assert rows['live'] == rows['rename']
        self.links(rows['live']['out']['history'], cert)
        for a, trial in rows.items():
            history = rows[a.removesuffix('_balance')]['out']['history']
            _, costs = self.history(history, a == 'motion')
            total = sum(map(sum, costs))
            paid = len(history)*self.n
            paths = trial['d']['paths']
            assert len(paths) == self.n
            wins = 0
            for i, path in enumerate(paths):
                keep = set(range(self.n))
                assert len(path) <= 8
                for k, bit in path:
                    keep = {u for u in keep if history[k]['column'][u] == bit}
                    total += costs[k][i]
                    paid += 1
                assert i in keep
                wins += len(keep) == 1
            bill = trial['bill']
            assert paid == bill['scalar'] and total == bill['permutation_steps']
            assert wins == trial['d']['wins'] and len(history) == bill['columns']
            hits[a] = wins
        return hits


def verify():
    assert __debug__
    t = process_time()
    report = json.loads((ROOT/'orbit_capability.result.json').read_bytes())
    pairs = json.loads((ROOT/'lens_pairs.json').read_bytes())
    assert report['plan_sha256'] == digest(CAP.read_bytes())
    assert pairs['plan_sha256'] == digest(PLAN.read_bytes())
    parent = json.loads((ROOT/'reflex_capability.plan.json').read_bytes())
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(), parent['packet022'],
                       'compass.protocol-language.v1')['slot']
    for key, stats in report['strata'].items():
        _, kind, number = key.split('_')
        total, blind, rescued, signal = Counter(), 0, 0, 0
        lines = (ROOT/('lens_'+kind+'.jsonl')).read_bytes().splitlines()
        assert len(lines) == 12
        for j, line in enumerate(lines):
            case = json.loads(line)
            rows, cert = case['rows'], case['cert']
            test = Test(kind, 1000*int(number)+j, slot)
            hits = test.grade(rows, cert)
            total.update(hits)
            assert stats['depths'][j] == cert['depth']
            assert case['flat'] == (len(set(k % 2 for k in test.sizes(test.origin))) == 1)
            if case['flat']:
                blind += 1
                assert hits['motion'] == 0
                rescued += hits['live'] > 0
                signal += hits['live']
        live = rows['live']['out']
        packet = open_record((ROOT/('lens_'+kind+'.holo')).read_bytes(), live['trace'][-1][-1], KIND)
        assert packet['history'] == live['history']
        assert dict(total) == stats['wins'] and blind == stats['blind'] and rescued == stats['rescued']
        row = pairs['rows'][key]
        assert row['signal'] == signal and row['candidate']['value'] == total['live']
        assert row['baseline']['value'] == max(total[a] for a in RIVALS)
        print(key, 'verified periods, depth, diagnoses and costs')
    print('verification CPU', process_time()-t)


if __name__ == '__main__':
    verify()
