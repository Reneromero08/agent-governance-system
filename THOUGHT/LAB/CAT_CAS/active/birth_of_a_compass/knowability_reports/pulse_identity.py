"""Post-score phase identity, limits and exact probability check. No rerun of devices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_pulse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, designing interventions by constructing an undetected response
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from fractions import Fraction
from itertools import permutations, product
import json
import sys
from audit_pulse import HERE, QQ_I, O, Z
from audit_cuts import det

PHASE = (O, QQ_I(0, 1), -O, QQ_I(0, -1))
WEIGHTS = dict(zip('+i-j', PHASE))
FULL = [(O,)+r for r in product(PHASE, repeat=3)]


def ramp(offset):
    return tuple(PHASE[(a*offset) % 4] for a in range(4))


def alternating(rows, cols):
    return det([[row[x] for x in cols] for row in rows])


def check_ramp():
    counts = []
    for k in range(1, 5):
        total = 0
        for offset in range(4):
            rows = [ramp(offset+t) for t in range(k)]
            for cols in permutations(range(4), k):
                value = alternating(rows, cols)
                expected = O
                for i, x in enumerate(cols):
                    expected *= PHASE[(offset*x) % 4]
                    for y in cols[:i]:
                        expected *= PHASE[x]-PHASE[y]
                assert value == expected and value
                total += 1
                if k > 1:
                    assert not alternating([ramp(offset)]*k, cols)
        counts.append(total)
    assert sum(counts) == 256
    # Outside the alternating-sign contract, xy - i yx can still vanish.
    a, b = ramp(0), ramp(1)
    assert a[0]*b[1]-PHASE[1]*a[1]*b[0] == Z
    print('nonzero minors by width', counts)


def weight(s):
    return [WEIGHTS[c] for c in s]


def response(pairs, recipe):
    assert len(recipe) == 2*len(pairs)
    value = O
    for j, (x, y) in enumerate(pairs):
        a, b = map(weight, recipe[2*j:2*j+2])
        value *= a[x]*b[y]-a[y]*b[x]
    return value


def probability(pairs, witness):
    # At the second length-12 probe the actual constraints have real integer entries.
    def choices(i):
        if witness is None:
            return FULL
        col = list(map(int, witness[i]))
        return [w for w in FULL if sum((t*v for t, v in zip(col, w)), Z)]
    answer = Fraction(1)
    for j, (x, y) in enumerate(pairs):
        X, Y = choices(2*j), choices(2*j+1)
        hits = sum(bool(a[x]*b[y]-a[y]*b[x]) for a in X for b in Y)
        answer *= Fraction(hits, len(X)*len(Y))
    return answer


def main():
    check_ramp()
    rows = [json.loads(line) for line in (HERE/'pulse_stream.jsonl').read_text().splitlines()]
    for r in rows[6:11]:
        pairs = r['task']
        for arm in ('live', 'cold', 'random', 'constant', 'ones'):
            for t in r['arms'][arm]['designs']:
                if t['rank'] == 1 and len(t['recipe']) == 2*len(pairs):
                    assert str(response(pairs, t['recipe'])) == t['delta']
    hard = rows[10]
    for arm in ('live', 'cold', 'random'):
        seq = [t for t in hard['arms'][arm]['designs'] if len(t['recipe']) == 12]
        assert seq[1]['rank'] == 1
        p = probability(hard['task'], seq[1]['witness'])
        assert p == Fraction(3, 4)**6
        print(arm, 'second probe hit probability', p, 'observed', seq[1]['delta'])
    # Count sufficient bounds for an actual alternative of rank at most the target.
    for tag, panel in [('signal', rows[:-1]), ('zero', rows[-1:])]:
        modes = [(r['target'], t['rank'], len(t['recipe'])) for r in panel
                 for t in r['arms']['live']['designs'] if t['witness'] is not None]
        print(tag, 'within direct sum budget', sum(n+k+1 <= d for d, n, k in modes), 'of', len(modes))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
