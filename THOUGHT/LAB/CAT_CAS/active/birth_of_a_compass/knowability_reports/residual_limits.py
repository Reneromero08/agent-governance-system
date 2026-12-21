"""Post-score witnesses for the residual compiler's limits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_residual.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning a failed transfer into new source measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from audit_residual import Source, failures, check_alignment, check_plan
from residual import Actuator, Compass, Plan


def forced(edges):
    # Is the second class already identical on every source reading
    # for some translation of the zero record? Connected implies uniqueness.
    d = {0: 0}
    while len(d) < 6:
        a, b = next((i, j) for e in edges for i, j in (e, e[::-1])
                    if i in d and j not in d)
        d[b] = (d[a]+3) % 6
    if any((3+d[a]-d[b]) % 6 for a, b in edges):
        return None
    return tuple(d[j] for j in range(6))


def main():
    with Path(__file__).with_name('residual_stream.jsonl').open() as f:
        *rows, summary = map(json.loads, f)
    assert summary['audits'] == 1 and sum(x['extra'] for x in rows) == 1
    # Stronger prior. Require each class to be closed under all leaf
    # permutations by itself. Try every value of a single entry.
    basis = Actuator(6)
    choices = {j: basis.complete({(1, 2): j}) for j in range(6)}
    assert [j for j, v in choices.items() if v is not None] == [0, 3]
    prior = Compass()
    prior.memory = {e: Fraction(v, 6) for e, v in choices[3].items()}
    counts = Counter()
    for row in rows:
        m, edges = row['m'], tuple(map(tuple, row['edges']))
        a, l = prior.setup(m)
        plan = Plan(a, l, edges)
        if row['kind'] == 'obstruction':
            assert row['status'] == 'miss' and check_alignment(a, l) == 3
            check_plan(l, plan, edges)
            src = Source(edges, row['d'], row['sign'])
            assert not failures(a.edges, row['d'], row['sign'], plan.send(src.read))
            continue
        assert (row['status'] == 'hit') == plan.ready
        assert plan.queries == [tuple(map(tuple, q)) for q in row['questions']]
        if plan.ready:
            assert list(plan.send(Source(edges, row['d'], row['sign']).read)) == row['program']
        if row['kind'] != 'census':
            continue
        d = forced(edges)
        if d is None:
            assert plan.ready
            counts['no forced ambiguity'] += 1
            continue
        # Apply the source-imposed ambiguity to *all* receiver pairs.
        z = {e: (3+d[e[0]]-d[e[1]]) % 6 for e in a.edges}
        assert all(z[e] == 0 for e in edges)
        assert plan.ready == (z == l.blind)
        if d.count(0) == 3:
            # A common program in the forced alignment. A source spanning
            # tree suffices to translate it for any actual transcript.
            p = tuple(d[:i].count(v) for i, v in enumerate(d))
            assert not failures(a.edges, (0,)*6, 0, p)
            assert not failures(a.edges, d, 3, p)
            assert row['category'] == 'direct'
            counts['compatible' if plan.ready else 'wrong alignment'] += 1
        else:
            assert row['category'] == 'impossible' and not plan.ready
            counts['incompatible'] += 1
    assert counts == {'no forced ambiguity': 2520, 'compatible': 78,
                      'wrong alignment': 702, 'incompatible': 360}
    print(counts)
    # Exhaust both named witnesses up to the global program phase.
    for d in [(0, 3, 3, 3, 0, 0), (0, 3, 3, 3, 3, 0)]:
        both = sum(not failures(basis.edges, (0,)*6, 0, (0,)+q)
                   and not failures(basis.edges, d, 3, (0,)+q)
                   for q in product(range(6), repeat=5))
        print(d, 'shared programs', both)
        assert bool(both) == (d.count(0) == 3)
    for subset in [rows, [r for r in rows if r['program']]]:
        print(len(subset), 'scored', Counter(r['status'] for r in subset),
              'cold hits', sum(r['cold'] for r in subset),
              'questions examined', sum(r['examined'] for r in subset))
        for cold in (False, True):
            calls = [(r['m'], r['m'] if cold else r['reads'],
                      cold or r['program'] is not None) for r in subset]
            print('cold' if cold else 'persistent', 'reads, source, receiver, expanded receiver',
                  sum(n for m, n, sent in calls), sum(2*m*n for m, n, sent in calls),
                  sum(m*(m-1) for m, n, sent in calls if sent),
                  sum(m*m*(m-1) for m, n, sent in calls if sent))


if __name__ == '__main__':
    assert __debug__
    main()
