"""Post-score memory deletion and sufficiency checks using only the frozen ledger.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering reusable interventions through conditional measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import Counter
import json
import sys

from audit_relay import HERE, probe
from relay import choose


def replay(rows, omit=None):
    # Inside the proved family the learned set equals truth after any
    # successful program, independent of its returning ordinary witness.
    memory, won = [], set()
    for i, r in enumerate(rows):
        plan, _ = choose(memory, i, 'live')
        winner = next((p for p in plan if p in r['truth']), None)
        if omit is None:
            live = r['arms']['live']
            assert plan == live['plan'] and winner == live['winner']
        if winner:
            won.add(i+1)
            if i+1 != omit:
                memory.append((winner, frozenset(r['truth'])))
    return won


def solve_keys(x):
    # A successful isolation always chooses the first nonzero letter.
    # For the fourth letter the first three were tested and the last inferred.
    keys = set()
    n = len(x['word'])
    for p in x['plan'][:x['position']]:
        keys.update(probe(p, k) for k in range(2, 65))
    recipe = probe(x['winner'], n)
    keys.update(recipe[:k] for k in range(2, n+1))
    for j, a in enumerate(x['word']):
        for b in '012'[:int(a)+1]:
            keys.add(recipe[:j]+(b,)+recipe[j+1:])
        recipe = recipe[:j]+(a,)+recipe[j+1:]
    keys.add(recipe)
    assert len(keys) == x['solve_reads']
    return keys


def credit(rows):
    memory, expired = [], []
    counts = Counter()
    for i, r in enumerate(rows):
        x = r['arms']['live']
        # A weaker record. Remove just the observed failures from the
        # first-pass possibilities. No extra sensor and no hidden answers.
        plan, _ = choose(memory, i, 'live')
        assert plan == x['plan']
        if not x['winner']:
            continue
        partial = set(x['shallow'])-set(plan[:x['position']])
        assert x['winner'] in partial and set(r['truth']) <= partial
        counts['false retained'] += len(partial-set(r['truth']))
        memory.append((x['winner'], frozenset(partial)))
        keys = solve_keys(x)
        for follow in (False, True):
            for e in x['events']:
                if (e['parent'] is not None) != follow:
                    continue
                w, j = e['w'], e['i']
                for a in '0123':
                    for b in '0123':
                        keys.add(tuple(w[:j]+a+b+w[j+2:]))
            if not follow:
                expired.append((x['reads']-len(keys), n := len(x['word'])))
                assert n >= 2
        assert len(keys) == x['reads']
        assert 2*sum(sum(map(len, p)) for p in keys) == x['ops']
    counts['extra reads'] = sum(k for k, n in expired)
    counts['extra applications'] = sum(2*k*n for k, n in expired)
    print('same four choices at all 48 encounters', dict(counts))


def main():
    rows = [json.loads(s) for s in (HERE/'relay_stream.jsonl').read_text().splitlines()]
    assert len(rows) == 49 and rows.pop()['alien']['identical_reads'] == 32
    credit(rows)
    won = replay(rows)
    depths, alternatives = {}, {}
    for i in sorted(won):
        keep = alternatives[i] = replay(rows, i)
        if won != keep:
            print('withhold storage of', i, 'lost', sorted(won-keep), 'gained', sorted(keep-won))
        depths[i] = 1+max((depths[j] for j in depths if i not in alternatives[j]), default=0)
    assert max(depths.values()) == 3 and depths[42] == 3
    assert not {r['arms']['live']['winner'] for r in rows[:23]}.intersection(rows[23]['truth'])
    x = rows[22]['arms']['live']
    assert '+++-' in x['predicted']
    assert '+jj+' in x['shallow'] and '+jj+' not in x['predicted']
    assert rows[22]['arms']['flat']['conflict']
    # Every seen program set may contain some valid alternative while an
    # entire unobserved convention has no universal winner in memory.
    for tag in range(4):
        group = [r for r in rows if sum(r['offsets']) % 4 == tag]
        full = [set(r['truth']) for r in group if len(r['truth']) == 6]
        assert full and all(q == full[0] for q in full)
        print(tag, 'earliest universal winner', next(
            (i+1 for i, r in enumerate(rows) if r['arms']['live']['winner'] in full[0]), None))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
