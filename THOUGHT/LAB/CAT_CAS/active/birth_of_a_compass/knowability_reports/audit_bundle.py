"""Check minimum handoffs by negative branches and physical receiver replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_bundle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certifying transfer with the least new evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product, combinations
import json
from random import Random
import sys
from time import perf_counter, process_time
from resource import getrusage, RUSAGE_SELF

from audit_chord import HERE, signature, hardware, root, expected, probe, FreshMeter
from bundle import Compiler, learned, KEYS, FULL

MODES = ('fused', 'single', 'identify', 'direct')


def tag(t):
    return sha256(json.dumps(t, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class Checker:
    def __init__(self, signatures, mixed):
        self.world = {signature((0,)+d, s): ((0,)+d, s)
                      for s in ((2, 0) if mixed else (2,)) for d in product(range(4), repeat=3)}
        assert set(signatures) == self.world.keys()
        self.states = frozenset(signatures)
        self.valid = {x: frozenset(p for p in FULL if expected(KEYS, d, s, probe(p, 12)))
                      for x, (d, s) in self.world.items()}
        self.covered = {p: frozenset(x for x in self.states if p in self.valid[x]) for p in FULL}

    @lru_cache(None)
    def possible(self, states, k):
        if not states:
            return True
        if k == 0:
            return False
        if len(states) > k*max(map(len, self.covered.values())):
            return False
        if k == 1:
            return any(states <= z for z in self.covered.values())
        # Meet in the middle. The last half can leave no uncovered world.
        if k == 2:
            return any(states-a <= b for a in self.covered.values() for b in self.covered.values())
        return any(self.possible(states-a-b, k-2)
                   for a, b in combinations(self.covered.values(), 2))

    def verify(self, support, plans):
        classes = {}
        for x in self.states:
            classes.setdefault(tuple(x[j] for j in support), set()).add(x)
        costs = {}
        for c in classes.values():
            least = next((k for k in range(1, 5) if self.possible(frozenset(c), k)), None)
            if least is None:
                assert all(v is None for v in plans.values())
                return None
            for x in c:
                costs[x] = least
        # A hidden state adversary only has to supply one bad outcome for
        # each possible first question. Use projections, not compiler nodes.
        work = {}
        for mode, plan in plans.items():
            assert plan is not None
            questions = [tuple(j for j in support if j in q)
                         for k in range(1, 2 if mode == 'single' else len(support)+1)
                         for q in combinations(support, k)]
            calls = [0]

            @lru_cache(None)
            def refute(states, depth):
                calls[0] += 1
                values = {costs[x] for x in states}
                if mode == 'identify':
                    distinct = len({tuple(x[j] for j in support) for x in states})
                    if distinct == 1:
                        return False
                    if depth and distinct > 4**depth:
                        return True
                elif len(values) == 1 and self.possible(states, next(iter(values))):
                    return False
                if not depth:
                    return True
                for q in questions:
                    children = {}
                    for x in states:
                        children.setdefault(sum(x[j] for j in q) % 4, set()).add(x)
                    if len(children) > 1 and not any(refute(frozenset(c), depth-1)
                                                     for c in children.values()):
                        return False
                return True

            if plan['depth']:
                assert refute(self.states, plan['depth']-1)
            work[mode] = calls[0]
            refute.cache_clear()
        return costs, work


def source(cells, d, s, plan, mode):
    m = FreshMeter(hardware(cells, d, s))
    ref = m.read(tuple(''.join(cells)))
    assert ref
    node = plan['tree']
    path = []
    while 'ask' in node:
        q = node['ask']
        assert mode != 'single' or len(q) == 1
        assert set(q) <= {KEYS.index(c) for c in cells}
        w = ''.join(c[::-1] if KEYS.index(c) in q else c for c in cells)
        v = m.read(tuple(w))/ref
        a = next(k for k in range(4) if root(k) == v)
        path.append((q, a))
        node = node['branch'][a]
    return node['send'], path, node['survivors'], m


def receive(layout, d, s, sent):
    m = FreshMeter(hardware(layout, d, s))
    for p in sent:
        if m.read(probe(p, 12)):
            return p, m
    raise AssertionError('no receiver signal')


def evaluate(check, compiler, support, rng):
    plans = {m: compiler.compile(support, m) for m in MODES[:-1]}
    result = check.verify(support, plans)
    if result is None:
        return dict(support=support, status='wall')
    costs, work = result
    cells = [KEYS[j] for j in support]
    outputs, cases = {}, []
    stats = {m: Counter() for m in MODES}
    classes = compiler.group(support)
    for x in compiler.family:
        d, s = check.world[x]
        layout = list(KEYS)
        rng.shuffle(layout)
        record = {}
        for mode in MODES:
            if mode == 'direct':
                sm = FreshMeter(hardware(cells, d, s))
                ref = sm.read(tuple(''.join(cells)))
                path = []
                for j in support:
                    w = ''.join(c[::-1] if KEYS[j] == c else c for c in cells)
                    a = sm.read(tuple(w))/ref
                    assert a == root(x[j])
                    path.append(((j,), x[j]))
                ids = classes[tuple(x[j] for j in support)]
                sent, left = compiler.cover(ids, costs[x]), ids.bit_count()
            else:
                sent, path, left, sm = source(cells, d, s, plans[mode], mode)
            assert len(sent) == costs[x] and any(p in check.valid[x] for p in sent)
            transcript = tuple(path)
            if (mode, transcript) not in outputs:
                outputs[mode, transcript] = (sent, left, set())
            fixed, size, group = outputs[mode, transcript]
            assert fixed == sent and size == left
            group.add(x)
            winner, rm = receive(layout, d, s, sent)
            assert winner == next(p for p in sent if p in check.valid[x])
            st = stats[mode]
            st['source_reads'] += len(sm.log)
            st['source_ops'] += sm.ops
            st['receiver_reads'] += len(rm.log)
            st['receiver_ops'] += rm.ops
            st['adds'] += 6*rm.slots
            st['products'] += 8*rm.slots
            st['width'+str(len(sent))] += 1
            st['attempt'+str(len(rm.log))] += 1
            st['max_depth'] = max(st['max_depth'], len(path))
            st['compound'] += sum(len(q) > 1 for q, z in path)
            st['unknown'] += left > 1
            st['short'] += left > classes[tuple(x[j] for j in support)].bit_count()
            # Independent uniform reassignment to any other frame in the family.
            st['changed_fail'] += sum(check.valid[y].isdisjoint(sent) for y in check.states if y != x)
            record[mode] = (path, sent, sm.digest.hexdigest(), rm.digest.hexdigest())
        cases.append((x, layout, record))
    for (mode, transcript), (sent, left, group) in outputs.items():
        assert left == len(group)
        if mode == 'identify':
            assert len({tuple(x[j] for j in support) for x in group}) == 1
    for mode, plan in plans.items():
        assert stats[mode]['max_depth'] == plan['depth']
    return dict(support=support, status='certified', stats=stats, refutations=work,
                classes=len(classes), visits={k: p['visits'] for k, p in plans.items()},
                digest=tag(cases), trees={k: tag(p['tree']) for k, p in plans.items()},
                sample=cases[0])


def historical(compiler, check):
    r = json.loads((HERE/'chord_stream.jsonl').read_text().splitlines()[72+39])
    cells = r['cells']
    support = tuple(i for i, c in enumerate(KEYS) if c in cells)
    frames = [((0, 1, 1, 1), 0), ((0, 3, 1, 1), 2)]
    plan = compiler.compile(support, 'fused')
    # Reverse just one occurrence per measured pair in the repeated layout.
    traces = []
    for d, s in frames:
        m = FreshMeter(hardware(cells, d, s))
        ref = m.read(tuple(''.join(cells)))
        node = plan['tree']
        while 'ask' in node:
            a = cells.copy()
            for j in node['ask']:
                i = cells.index(KEYS[j])
                a[i] = a[i][::-1]
            v = m.read(tuple(''.join(a)))/ref
            node = node['branch'][next(k for k in range(4) if v == root(k))]
        traces.append((m.digest.hexdigest(), node['send']))
        receive(KEYS, d, s, node['send'])
    assert traces[0] == traces[1] and len(traces[0][1]) == 2
    assert check.valid[signature(*frames[0])].isdisjoint(check.valid[signature(*frames[1])])
    return dict(cells=cells, depth=plan['depth'], trace=traces[0])


def census():
    rng = Random(920100)
    for mixed, family in enumerate(learned()):
        compiler = Compiler(family)
        check = Checker(family, mixed)
        for k in range(3, 7):
            for q in combinations(range(6), k):
                yield dict(mixed=mixed, **evaluate(check, compiler, q, rng))
        print('family, cover checks', len(family), compiler.covers, flush=True)
        if mixed:
            yield dict(historical=historical(compiler, check))


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'bundle_stream.jsonl'
    old = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert old[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()
            if i % 7 == 0:
                print(i, [s['max_depth'] for s in row.get('stats', {}).values()], flush=True)
        assert i == 84 and len(old) <= 85
    print('elapsed cpu KiB', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
