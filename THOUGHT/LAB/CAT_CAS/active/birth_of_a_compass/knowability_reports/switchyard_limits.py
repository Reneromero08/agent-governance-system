"""Post-score proof witnesses. No interventions in the scored learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_switchyard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive synthesis of controls and calibration experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path
from random import Random

import numpy as np

from audit_switchyard import boards, Meter, act
from switchyard import Compass, Direct, insert


def ambiguous(agent, table):
    # Even granting every true direction, an unmeasured polynomial on
    # the quotient by that direction can change the primitive action.
    n = len(table)
    features = Direct(n)
    missing = []
    for p, col in enumerate(table):
        v, = {x ^ y for x, y in enumerate(col) if x != y}
        pivot = v & -v
        rows = {}
        for x, q in agent.cache:
            if p == q:
                z = x ^ v if x & pivot else x
                insert(rows, features.feature(z), 0)
        dim = 1+n*(n-1)//2
        assert len(rows) <= dim
        if len(rows) < dim:
            missing.append(p)
    return missing


def proof_from_walk(i, table, receipt):
    """Use only the already-paid trajectory to reconstruct the response
    functions. Hidden tables stay on the meter and in the verifier."""
    n = len(table)
    walk, meter = Direct(n), Meter(table)
    rng = Random(921120+i)
    meter.trip((rng.randrange(n) for _ in range(receipt['reads'])), walk.accept)
    assert meter.summary() == {**receipt, 'first': list(map(tuple, receipt['first']))}
    assert all(len(t) == len(walk.tests) for t in walk.tables)
    # Evaluate the polynomial at every point using a separate elimination.
    states = np.arange(1 << n)
    effect = []
    for rows in walk.tables:
        def predict(x):
            f, out = walk.feature(x), 0
            for k in sorted(rows, reverse=True):
                if f & (1 << k):
                    a, b = rows[k]
                    f ^= a
                    out ^= b
            assert f == 0
            return out
        effect.append(np.array([predict(x) for x in range(1 << n)]))
    cols = np.array(table)
    assert (cols == (effect ^ states)).all()
    steps = []
    for values in effect:
        delta, = set(values.tolist())-{0}
        steps.append(delta)
    assert len(set(steps)) == n
    parents = [[q for q, v in enumerate(steps) if (e != e[states ^ v]).any()]
               for e in effect]
    # A proof by induction for the acyclic case. Preserve cycles as open.
    library = {}
    while len(library) < n:
        p = next((p for p in range(n) if p not in library
                  and all(j in library for j in parents[p])), None)
        if p is None:
            return None
        incident = parents[p]
        assert len(incident) <= 2
        if not incident:
            word = [p]
        else:
            a = min(incident, key=lambda j: len(library[j]))
            pair = [p]+library[a]+[p]+library[a]
            odd = False
            if len(incident) == 2:
                b, = set(incident)-{a}
                x, y = steps[a], steps[b]
                odd = bool(effect[p][0] ^ effect[p][x] ^ effect[p][y] ^ effect[p][x ^ y])
            if odd:
                word = pair + library[b] + pair + library[b]
            else:
                word = pair
        assert (act(cols, word, states) == (states ^ steps[p])).all()
        library[p] = word
    return [len(library[j]) for j in range(n)]


def counterexamples():
    # A first successful primitive can mask its own prerequisite.
    cols = [[x ^ int(not (x & 2)) for x in range(4)], [x ^ 2 for x in range(4)]]
    a = Compass(2, Meter(cols).trip)
    assert a.learn() == 'stalled' and a.installed == [0]
    xs = np.arange(4)
    assert (act(np.array(cols), [0, 1, 0, 1], xs) == (xs ^ 1)).all()
    # Off-family twin. The cubic term on the last pulse is invisible
    # on the whole calibration transcript even though it defeats deployment.
    receipts = []
    for anomaly in (False, True):
        table = [[x ^ (1 << j) for x in range(16)] for j in range(4)]
        if anomaly:
            table[3][7], table[3][15] = 7, 15
        meter = Meter(table)
        agent = Compass(4, meter.trip)
        assert agent.learn() == 'full'
        receipts.append((meter.summary(), agent.log))
        assert (act(np.array(table), agent.request(8), np.array([7]))[0] == 15) != anomaly
    assert receipts[0] == receipts[1]
    print('cubic twin', receipts[0][0])


def main():
    path = Path(__file__).with_name('switchyard_stream.jsonl')
    rows = list(map(json.loads, path.read_text().splitlines()))
    lengths, unvisited, outside, delayed = {}, Counter(), Counter(), Counter()
    unknown, under = Counter(), Counter()
    for i, (row, (_, _, _, table)) in enumerate(zip(rows, boards(), strict=True)):
        kind, walk = row['regime'], row['walk']
        if walk['ready']:
            proof = proof_from_walk(i, table, walk['meter'])
            assert (proof is not None) == (kind == 'ordered')
            if proof:
                lengths[i] = proof
        meter = Meter(table)
        agent = Compass(row['n'], meter.trip)
        status = agent.learn()
        assert status == row['status'] and meter.summary()['trace'] == row['meter']['trace']
        missing = ambiguous(agent, table)
        unknown[kind] += len(missing)
        under[kind] += bool(missing)
        scope = {0}
        for v in agent.directions:
            scope |= {x ^ v for x in scope}
        unvisited[kind] += len(scope-meter.visited)*len(agent.words)
        outside[kind] += len(meter.visited-scope)
        delayed[kind] += len(set(row['audit']['raw'])-set(agent.installed))
    assert len(lengths) == 24
    print('post-score proof', len(lengths), max(map(max, lengths.values())),
          sum(map(sum, lengths.values())), 'board 36', lengths[36])
    print('unvisited state/word pairs in scope', unvisited,
          'visited outside', outside, 'raw absent', delayed)
    print('ambiguous primitive tables', unknown, 'boards', under)
    for kind in ('ordered', 'unrestricted'):
        subset = [r for r in rows if r['regime'] == kind]
        for n in (6, 9, 12, None):
            t = [r for r in subset if not n or r['n'] == n]
            print(kind, n, 'installed, globally correct, reached full, walk full, walk cheaper, reads, walk reads, deploy',
                  sum(len(r['steps']) for r in t),
                  sum(x['global_correct'] == 1 << r['n'] for r in t for x in r['audit']['tests']),
                  sum(r['audit']['reached'] == 1 << r['n'] for r in t),
                  sum(r['walk']['ready'] for r in t),
                  sum(r['walk']['ready'] and r['walk']['meter']['reads'] <= r['meter']['reads'] for r in t),
                  sum(r['meter']['reads'] for r in t),
                  sum(r['walk']['meter']['reads'] for r in t), sum(r['deployment'] for r in t))
        print('final pairs', sum(len(r['steps'])*(1 << len(r['steps'])) for r in subset),
              'timed links', Counter(len(r['audit']['timed_path'])-1 for r in subset),
              'final rejections', Counter(reason for r in subset
              for k, p, reason in r['rejects'] if k == len(r['steps'])))
    counterexamples()


if __name__ == '__main__':
    assert __debug__
    main()
