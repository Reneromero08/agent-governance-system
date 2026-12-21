"""Seal, replay and independently audit reversible switchboard calibration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_switchyard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive synthesis of controls and calibration experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time, perf_counter

import numpy as np

from switchyard import Compass, Cap, Direct, LIMIT, WORD


def boards():
    rng = Random(921119)
    for n in (6, 9, 12):
        for regime in ('ordered', 'unrestricted'):
            for _ in range(8):
                gates = []
                for i in range(n):
                    choices = list(range(i)) if regime == 'ordered' else [j for j in range(n) if i != j]
                    args = rng.sample(choices, min(2, len(choices)))
                    keys = range(1 << len(args))
                    options = [t for t in range(1, 1 << len(keys))
                               if all(any((t >> x ^ t >> (x ^ (1 << j))) & 1 for x in keys)
                                      for j in range(len(args)))]
                    gates.append((i, args, rng.choice(options)))
                image = [0]
                basis = []
                while len(basis) < n:
                    v = rng.randrange(1, 1 << n)
                    if v not in image:
                        image += [x ^ v for x in image]
                        basis.append(v)
                rng.shuffle(gates)
                transitions = []
                for i, args, table in gates:
                    col = [0]*len(image)
                    for x, shown in enumerate(image):
                        key = sum(((x >> k) & 1) << j for j, k in enumerate(args))
                        fire = (table >> key) & 1
                        col[shown] = image[x ^ (fire << i)]
                    assert all(col[y] == x for x, y in enumerate(col))
                    transitions.append(col)
                yield regime, basis, gates, transitions


class Meter:
    def __init__(self, table):
        self.table = table
        self.visited, self.first, self.ends = {0}, {}, []
        self.digest = sha256()
        self.paid = self.peak = 0

    def trip(self, word, accept=None):
        if accept is None and self.paid+len(word) > LIMIT:
            raise Cap()
        x, trace, data, undo = 0, [], bytearray(), bytearray()
        for p in word:
            assert self.paid < LIMIT
            undo.append(p)
            y = self.table[p][x]
            self.paid += 1
            self.visited.add(y)
            if x != y:
                self.first.setdefault(p, self.paid)
            trace.append(y)
            data.extend((p, y & 255, y >> 8))
            done = accept and accept(x, p, y)
            x = y
            if done:
                break
        for p in reversed(undo):
            x = self.table[p][x]
        assert x == 0
        self.ends.append(self.paid)
        self.peak = max(self.peak, len(trace))
        self.digest.update(bytes(data)+b'\xff')
        return trace

    def summary(self):
        return dict(reads=self.paid, moves=2*self.paid, visits=len(self.visited),
                    first=sorted(self.first.items()), excursions=len(self.ends),
                    peak=self.peak, trace=self.digest.hexdigest())


def reach(table, banned=None):
    queue = deque([0])
    seen, active = {0}, set()
    while queue:
        x = queue.popleft()
        for p, col in enumerate(table):
            if p == banned:
                continue
            y = col[x]
            if y != x:
                active.add(p)
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return seen, active


def longest(nodes, edges):
    paths = {}
    for j in nodes:
        base = max((paths[i] for i, k in edges if k == j), key=len, default=[])
        paths[j] = base+[j]
    return max(paths.values(), default=[], key=len)


def act(cols, word, xs):
    out = xs
    for p in word:
        out = cols[p][out]
    return out


def verify(agent, meter, table):
    n = len(table)
    cols = np.array(table, dtype=np.intp)
    all_x = np.arange(1 << n)
    reached, active = reach(table)
    assert meter.visited <= reached and meter.first.keys() <= active
    banned = [reach(table, p) for p in range(n)]
    final = [0]
    masks = {0: ()}
    for i, (v, word) in enumerate(zip(agent.directions, agent.words, strict=True)):
        assert v not in masks and 0 < len(word) <= WORD
        masks.update({x ^ v: used+(i,) for x, used in masks.items()})
        final += [x ^ v for x in final]
    assert set(final) == set(masks) and set(final) <= reached
    # Check requested masks by composition of certified actions. This also
    # checks cancellation in the learner's deployed word constructor.
    for x in range(1 << n):
        w = agent.request(x)
        if x not in masks:
            assert w is None
        else:
            assert w is not None
            pos = 0
            for p in w:
                pos = table[p][pos]
            assert pos == x
    physical, strict, timed, tests = [], [], [], []
    final_set = np.array(final)
    unseen = np.array(sorted(set(range(1 << n))-meter.visited), dtype=np.intp)
    for k, item in enumerate(agent.log):
        p, word, v = item['pulse'], item['word'], item['delta']
        assert p in meter.first
        domain = final_set[:1 << (k+1)]
        ok = act(cols, word, all_x) == (all_x ^ v)
        assert ok[domain].all() and ok[final_set].all()
        end = meter.ends[item['experiments']-1]
        tests.append(dict(global_correct=int(ok.sum()), unvisited=int(ok[unseen].sum()),
                          certified=len(domain), paid=end))
        for i, earlier in enumerate(agent.installed[:k]):
            if p in banned[earlier][1]:
                continue
            physical.append((earlier, p))
            shorter = [q for q in word if q != earlier]
            if len(shorter) == len(word):
                continue
            bad = act(cols, shorter, domain) != (domain ^ v)
            if bad.any():
                strict.append((earlier, p))
                if tests[i]['paid'] < meter.first[p]:
                    timed.append((earlier, p))
    def path(edges):
        return longest(agent.installed, edges)
    raw = [p for p, col in enumerate(table)
           if col[0] and all((x ^ y) == col[0] for x, y in enumerate(col))]
    return dict(reached=len(reached), active=sorted(active), raw=raw,
                residual=len(reached)-len(final), unseen=len(unseen),
                banned=[(len(r), sorted(a)) for r, a in banned],
                tests=tests, physical=physical, strict=strict, timed=timed,
                physical_path=path(physical), strict_path=path(strict), timed_path=path(timed))


def walk(table, seed, matched):
    n = len(table)
    meter = Meter(table)
    direct = Direct(n)
    rng = Random(seed)
    ranks = lambda: [len(t) for t in direct.tables]
    at_cost = []
    def update(x, p, y):
        full = direct.accept(x, p, y)
        if meter.paid == matched or (full and meter.paid < matched):
            at_cost.append((ranks(), len(direct.seen)))
        return full
    # Fixed stream, generated lazily enough for the single trip.
    word = (rng.randrange(n) for _ in range(LIMIT))
    meter.trip(word, update)
    full = min(ranks()) == len(direct.tests)
    result = dict(meter=meter.summary(), ranks=ranks(), needed=len(direct.tests),
                  seen=len(direct.seen), matched=at_cost, features=len(direct.features),
                  ready=full, offline=None)
    if full:
        offline = Compass(n, direct.simulate)
        end = offline.learn()
        scope = [0]
        cols = np.array(table)
        for step in offline.log:
            scope += [x ^ step['delta'] for x in scope]
        xs = np.array(scope)
        for step in offline.log:
            assert (act(cols, step['word'], xs) == (xs ^ step['delta'])).all()
        result['offline'] = dict(status=end, steps=offline.log, cache=offline.peak_cache)
    return result


def run(index, case):
    regime, basis, gates, table = case
    n = len(table)
    start = process_time()
    meter = Meter(table)
    learner = Compass(n, meter.trip)
    end = learner.learn()
    first = process_time()
    other = walk(table, 921120+index, meter.paid)
    second = process_time()
    if other['ready'] and end != 'budget':
        assert other['offline']['steps'] == learner.log and other['offline']['status'] == end
    audit = verify(learner, meter, table)
    if end == 'full':
        assert not audit['residual'] and len(learner.log) == n
    row = dict(board=index, n=n, regime=regime, basis=basis, gates=gates, status=end,
               steps=learner.log, rejects=learner.reject, cache=learner.peak_cache,
               meter=meter.summary(), deployment=sum(map(len, learner.words)),
               walk=other, audit=audit)
    return row, (first-start, second-first, process_time()-second)


def main(write):
    path = Path(__file__).with_name('switchyard_stream.jsonl')
    old = path.read_text().splitlines(True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    totals = [0.0]*3
    with path.open('a' if write else 'r') as f:
        for i, board in enumerate(boards()):
            row, timing = run(i, board)
            totals = [a+b for a, b in zip(totals, timing)]
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert line == old[i], i
            else:
                assert write
                f.write(line)
                f.flush()
            print(i, row['status'], len(row['steps']), row['meter']['reads'],
                  row['walk']['ready'], row['audit']['timed_path'], flush=True)
        assert i == 47 and len(old) <= i+1
    print('elapsed cpu peakKiB and arm cpu', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss, totals)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
