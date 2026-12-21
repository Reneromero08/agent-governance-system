"""Post-score even-alphabet theorem check. No four-port measurements or tuning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_bundle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certifying transfer with the least new evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import json
import sys


def ratio(i, j, d, c, m):
    return (c+d[i]-d[j]) % m


def works(p, d, c, m):
    # Relative exponent of the two contributions on each unordered pair.
    return all((ratio(i, j, d, c, m)+p[i]-p[j]) % m != m//2
               for i, j in combinations(range(len(p)), 2))


def common(frame1, frame2, m):
    # Generic partial assignments, without supplying a color partition.
    def extend(p):
        j = len(p)
        if j == len(frame1):
            return p
        for x in range(m):
            if any((ratio(i, j, d, c, m)+a-x) % m == m//2
                   for i, a in enumerate(p) for d, c in ((frame1, 0), (frame2, m//2))):
                continue
            q = extend(p+(x,))
            if q:
                return q
        return None
    return extend((0,))


def synthesize(m):
    # A triangle with all extra leaves at 0. Observe 01 and 02.
    # For each additional letter try the direct question and, if no
    # common continuation exists, its composition with the unused 12.
    # Use zero answers as representatives. Translation transports them.
    questions = [((0, 1),), ((0, 2),)]
    a, b = (0, 0, 0), (0, m//2, m//2)
    rejected = []
    for j in range(3, m):
        for use in range(2):
            u = a+(use*ratio(1, 2, a, 0, m) % m,)
            v = b+((m//2+use*ratio(1, 2, b, m//2, m)) % m,)
            p = common(u, v, m)
            if p:
                a, b = u, v
                questions.append(((0, j),)+(((1, 2),) if use else ()))
                break
            rejected.append((j, use))
        else:
            raise AssertionError('neither question extends')
    return questions, p, rejected


def execute(answers, questions, base, m):
    # At zero sign, the first two ratios give -d1 and -d2.
    # The 12 contribution is therefore answer[1]-answer[0].
    u = (0,)+tuple(((answers[1]-answers[0] if len(q) == 2 else 0)-y) % m
                 for y, q in zip(answers, questions, strict=True))
    return tuple((x-y) % m for x, y in zip(base, u, strict=True))


def six():
    m = 6
    questions, base, rejected = synthesize(m)
    edges = [(0, j) for j in range(1, m)]+[(1, 2)]
    common_by_reading = {}
    hist = Counter()
    for rest in product(range(m), repeat=m-1):
        d = (0,)+rest
        for c in (0, m//2):
            a = tuple(sum(ratio(i, j, d, c, m) for i, j in q) % m for q in questions)
            p = execute(a, questions, base, m)
            assert works(p, d, c, m)
            assert common_by_reading.setdefault(a, p) == p
            hist[a] += 1
    assert len(hist) == 6**5 and set(hist.values()) == {2}
    # For each omitted direct edge use a fixed reference world. Retain
    # every setting consistent with all other answers. No program can
    # serve all these settings. Any shorter adaptive path at the reference
    # world omits at least one such edge.
    ref = (0,)*m
    for omitted in edges:
        same = [(d, c) for tail in product(range(m), repeat=m-1) for d in [(0,)+tail]
                for c in (0, m//2) if all(ratio(i, j, d, c, m) == m//2
                                         for i, j in edges if (i, j) != omitted)]
        assert (ref, m//2) in same
        assert not any(all(works(p, d, c, m) for d, c in same)
                       for tail in product(range(m), repeat=m-1) for p in [(0,)+tail])
    print('settings, transcripts, omitted-edge obstructions', sum(hist.values()), len(hist), len(edges))
    print('questions', questions, 'rejected partial plans', rejected, 'zero-answer program', base)


def unstructured():
    # One distinct missing pair per proposed program can cancel that program.
    # A ratio with exponent z contributes p_b + i^z p_a at that cell.
    for a, b in product(range(4), repeat=2):
        assert sum((z+a-b) % 4 == 2 for z in range(4)) == 1
    rows = [json.loads(line) for line in Path(__file__).with_name(
        'bundle_stream.jsonl').read_text().splitlines()]
    assert len(rows) == 85
    affected = 0
    for r in rows[:-1]:
        min_width = 7-len(r['support'])
        affected += sum(r['stats']['fused'].get('width'+str(k), 0) for k in range(1, min_width))
    print('shorter than every unconstrained guarantee', affected)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    six()
    unstructured()
