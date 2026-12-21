"""Post-score identifiability from signed comparisons inside paid tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering reusable interventions through conditional measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from itertools import combinations, product
import json
import sys

from audit_relay import HERE, options

ARG = {'1': 0, 'I': 1, '-1': 2, '-I': 3}


def observations(events):
    # Treat the recorded two-term tables as labeled edges.
    edges = {}
    for event in events:
        table = event['table']
        if len(table) == 1:
            continue
        (a, s), (b, t) = table
        assert s == '1' and a == b[::-1] and a < b
        assert edges.setdefault(a, ARG[t]) == ARG[t]
    phases = set()
    for a, b, c in combinations('0123', 3):
        if {a+b, b+c, a+c} <= edges.keys():
            phases.add((edges[a+b]+edges[b+c]-edges[a+c]) % 4)
    return edges, phases


def minimum_covers(sets):
    # Branch on a constrained observation. Every explanation must include
    # one of its candidates. There is no prescribed number of frames.
    def visit(remaining, budget):
        if not remaining:
            return {frozenset()}
        if not budget:
            return set()
        chosen = min(remaining, key=len)
        return {s | {d} for d in chosen
                for s in visit([r for r in remaining if d not in r], budget-1)}
    assert all(sets)
    for n in range(1, len(sets)+1):
        found = visit(sets, n)
        if found:
            return found
    raise AssertionError('empty')


def infer(history):
    # The prior here is one common edge phase plus differences of letter
    # potentials. Neither frame labels nor measured failure sets are inputs.
    potential = [(0,)+p for p in product(range(4), repeat=3)]
    data = [observations(events) for events in history]
    phases = set().union(*(z for _, z in data))
    assert len(phases) == 1
    common, = phases
    candidates = {frozenset(d for d in potential if all(
        (common+d[int(a)]-d[int(b)]) % 4 == z for (a, b), z in edges.items()))
                  for edges, _ in data}
    return common, minimum_covers(candidates)


def main():
    rows = [json.loads(s) for s in (HERE/'relay_stream.jsonl').read_text().splitlines()][:48]
    history, changes, last = [], {}, None
    for i, r in enumerate(rows, 1):
        x = r['arms']['live']
        if x['winner']:
            history.append(x['events'])
            common, found = infer(history)
            first = [[e for e in group if e['parent'] is None] for group in history]
            assert common == 2 and infer(first) == (common, found)
            if found != last:
                changes[i] = found
                print(i, 'minimum', len(next(iter(found))), 'covers', len(found),
                      'forced', sorted(frozenset.intersection(*found)))
                last = found
    # Only after inference compare with the withheld labels and answers.
    assert max(changes) == 24 and len(last) == 1
    frames, = last
    assert frames == frozenset(tuple(r['offsets']) for r in rows) and len(frames) == 4
    sets = {d: options(('0123',), d) for d in frames}
    assert all(len(s) == 6 for s in sets.values())
    assert all(a.isdisjoint(b) for a, b in combinations(sets.values(), 2))
    for r in rows:
        assert sets[tuple(r['offsets'])] <= set(r['truth'])
    misses = [i for i, r in enumerate(rows, 1) if i > 24 and not r['arms']['live']['winner']]
    print('later misses', misses, 'unique frames', sorted(frames))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
