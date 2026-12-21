"""Post-score rigidity and ambiguity tests. No sensor access and no tuning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_loom.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing portable interventions from inferred response factors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from itertools import permutations, product, combinations
import json
import sys

from audit_loom import (ALPHABET, FULL, HERE, ONES, Z, coverage, extend, gain, lap,
                        law, root)

ZERO = [0]*4
SYMBOLS = '+i-j'


def row(exponents):
    return ''.join(SYMBOLS[x % 4] for x in exponents)


def ratios(cycle, twist):
    return [tuple((SYMBOLS.index(b)-SYMBOLS.index(a)+d-twist[0]) % 4
                  for a, b, d in zip(cycle[j-1], cycle[j], twist, strict=True))
            for j in range(len(cycle))]


def automaton():
    # Column phases factor out, so normalize the initial row to all ones.
    steps = [(0,)+p for p in permutations((1, 2, 3))]
    for r in FULL:
        safe = all(gain(c, ZERO, [ONES, r]) for c in ALPHABET[:6])
        assert safe == (r in [row(x) for x in steps])
    triples = blocks = 0
    for a, b in product(steps, repeat=2):
        rows = [ONES, row(a), row([x+y for x, y in zip(a, b)])]
        safe = all(gain(c, ZERO, rows) for c in ALPHABET[6:10])
        assert safe == (rows[0] != rows[2])
        triples += int(safe)
        for d in steps:
            last = row([x+y+z for x, y, z in zip(a, b, d)])
            second = all(gain(c, ZERO, rows[1:]+[last]) for c in ALPHABET[6:10])
            if safe and second:
                assert gain('0123', ZERO, rows+[last])
                blocks += 1
    assert (triples, blocks) == (30, 150)
    # The four-cycle of changing increments is a counterexample to uniqueness.
    example = [ONES, row(steps[0]), row([(x+y) for x, y in zip(steps[0], steps[1])]),
               row(steps[1])]
    assert coverage(ZERO, example) == ALPHABET and len(set(ratios(example, ZERO))) > 1
    print('legal increments, pairs and triples', len(steps), triples, blocks,
          'nonconstant increments example', example)


def admissible(records):
    # Extra prior for this analysis only: alternating cells and a common unknown twist.
    differences = {}
    for table in records:
        for w, v in table.items():
            for i in range(len(w)-1):
                a, b = w[i:i+2]
                swap = w[:i]+b+a+w[i+2:]
                d = next(j for j in range(4) if -root(j)*v == table[swap])
                assert differences.setdefault((int(a), int(b)), d) == d
    return [(0,)+u for u in product(range(4), repeat=3)
            if all((((0,)+u)[a]-((0,)+u)[b]) % 4 == d
                   for (a, b), d in differences.items())]


def hidden_slices(history, holdouts):
    # Restrict known tensors, with no access to a new sensor value.
    twist = history[0]['offsets']
    for r in history:
        for c in r['learned']:
            terms = dict(law(c, twist))
            for k in range(2, len(c)):
                for choose in combinations(c, k):
                    tail = ''.join(a for a in c if a not in choose)
                    piece = {w[:-len(tail)]: v for w, v in terms.items() if w.endswith(tail)}
                    first = piece[min(piece)]
                    assert {w: v/first for w, v in piece.items()} == dict(law(''.join(choose), twist))
    second = dict(law('013', twist))
    assert '013' in history[1]['learned'] and second['031'] == -second['301'] != Z
    assert '03' not in history[4]['learned']
    a, b = history[3]['cycle'], history[4]['cycle']
    assert b == a[1:]+a[:1]
    for cycle, zero, lost in ((a, [1, 4], 1), (b, [0, 3], 5)):
        assert [i for i in range(len(cycle)) if not gain('03', twist, extend(cycle, 2, i))] == zero
        missing = []
        for h in holdouts:
            pos = 0
            for c in h['cells']:
                if not gain(c, twist, extend(cycle, len(c), pos)):
                    assert c == '03'
                    missing.append(h['index'])
                pos += len(c)
        assert len(set(missing)) == lost
    print('shifted history 4 to 5: same orbit, different origin, one to five first-lap misses')


def report(index, history, holdouts):
    twist = history[0]['offsets']
    past = []
    first_closed = None
    hits, changes = [], []
    for r in history:
        past.extend(dict(law(c, twist)) for c in r['cells'])
        options = admissible(past)
        assert tuple((x-twist[0]) % 4 for x in twist) in options
        if len(options) == 1 and first_closed is None:
            first_closed = r['index']+1
        def responds(c, schedule):
            return bool(lap(c, twist, extend(schedule, sum(map(len, c)))))
        current = responds(r['cells'], r['prior'])
        assert current == (r['first'] != '0') and responds(r['cells'], r['cycle'])
        if not current:
            changes.append(r['index']+1)
        hits.append(sum(responds(h['cells'], r['cycle']) for h in holdouts))
    final = history[-1]['cycle']
    quotient = ratios(final, twist)
    assert len(set(quotient)) == 1 and sorted(quotient[0]) == list(range(4))
    assert hits[-1] == 8 and len(options) == 1
    print(index, 'first identifiable with prior', first_closed, 'repaired failures', changes,
          'first-lap hits by historical schedule', hits, 'adjusted step', quotient[0])
    # Any single normalized phase ratio can only be safe in one of these two frames.
    return {r for r in FULL if all(gain(c, twist, [ONES, r]) for c in ALPHABET[:6])}


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    automaton()
    rows = [json.loads(s) for s in (HERE/'loom_stream.jsonl').read_text().splitlines()]
    assert len(rows) == 39
    hidden_slices(rows[11:22], rows[30:38])
    a, b = [report(i, rows[11*i:11*i+11], rows[22+8*i:30+8*i]) for i in range(2)]
    assert len(a) == len(b) == 6 and not a & b
    print('shared pair-safe phase increments', len(a & b))
