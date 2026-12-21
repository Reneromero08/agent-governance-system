"""Holdout stream, action span checks, all-future grading and deletion tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_skeleton.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring a language of tests without choosing a metric or coefficients
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from adjoint_identity import proof
from audit_adjoint import (unitary, hermitian, combine, previous, future, ep, QQ_I,
                           Q, LETTERS, Virtual, span, mix, inner, Z, laws)
from skeleton import Language

HERE = Path(__file__).resolve().parent
GAINS = [(2, 1), (-1, 2), (3, -1), (-2, -3)]


def numeric_rules(book):
    def convert(t):
        f = Fraction(t)
        return Q(f.numerator, f.denominator)
    return {k: {w: convert(z) for w, z in coeff.items()} for k, coeff in book.items()}


def cycle(n, order):
    m = ep.identity(n)
    for i, j in zip(order, order[1:]+order[:1]):
        m[i][i], m[j][i] = ep.Z, ep.U
    return m


def rescale(m, gain):
    r, s = gain
    return [[(r*a-s*b, r*b+s*a) for a, b in row] for row in m]


def shear(m):
    # T M T^-1 with T = I + 2 e_1 e_last^T, indices starting at zero.
    a = [row.copy() for row in m]
    for row in a:
        u, v = row[-1]
        x, y = row[1]
        row[-1] = (u-2*x, v-2*y)
    a[1] = [(u+2*x, v+2*y) for (u, v), (x, y) in zip(a[1], a[-1])]
    return a


def cases():
    rng = Random(914308)
    for regime in ('dense', 'diagonal'):
        for n in (3, 4, 5):
            for name in 'LR':
                u, v = unitary(rng, n, 3), unitary(rng, n, 4)
                h, k = hermitian(rng, n), hermitian(rng, n)
                if regime == 'diagonal':
                    for a in (h, k):
                        for i in range(n):
                            for j in range(n):
                                if i != j:
                                    a[i][j] = ep.Z
                if name == 'L':
                    m = [combine(u, v, j) for j in (1, -1)]+[h, k]
                else:
                    m = [combine(x, y, j) for j in (1, -1) for x, y in ((u, h), (v, k))]
                yield regime, name, [rescale(a, rng.choice(GAINS)) for a in m]
    for tag, order in [('hybrid', [0, 1, 2]), ('hybrid', [0, 2, 3]), ('hybrid', [0, 3, 1]),
                       ('only0', []), ('only2', [0, 1, 2])]:
        m = [ep.identity(4) for _ in LETTERS]
        if tag != 'only2':
            m[0] = cycle(4, list(range(4)))
        if order:
            m[2] = cycle(4, order)
        yield tag, '-', [rescale(a, rng.choice(GAINS)) for a in m]


def matrix(w, p):
    entries = []
    for vec in ep.identity(w.n):
        for k in p:
            vec = ep.act(w.ops[k], vec)
        entries.extend(QQ_I(a, b) for a, b in vec)
    return tuple(entries)


def covered(w, language):
    # Direct physical matrix span, with the ordinary Euclidean inner product.
    valid = ''
    for k in LETTERS:
        images = [matrix(w, p) for p in language.choices[k]]
        dual = tuple(QQ_I(a, b) for vec in ep.identity(w.n)
                     for a, b in ep.act(w.reverse[k], vec))
        if span(images+[dual]) == span(images):
            valid += k
    return valid


def solve(w, language, deny=lambda p: False):
    m = ep.Meter(w)
    r = language.learn(m.read, deny)
    assert m.cost == r['stats']['ops'] and m.seen == set(r['cache'])
    return r, dict(**future(w, r, True), **r['stats'], lamp=len(m.seen),
                   prep=r['prep'], tests=r['tests'], digest=m.digest.hexdigest())


def numeric(w, rules):
    m = ep.Meter(w)
    v = Virtual(m.read, rules)
    valid = laws(w, rules)
    try:
        r = v.run()
    except AssertionError:
        # The original compiler asserts nonnegative projection residuals.
        # Only count an observed violation of that assertion as a refusal.
        import traceback
        last = traceback.extract_tb(sys.exc_info()[2])[-1]
        if not (last.filename.endswith('interference.py') and 'delta.x' in last.line and valid != LETTERS):
            raise
        result = dict(status='invalid projection')
    else:
        result = future(w, r)
    return dict(**result, laws=valid, lamp=len(m.seen), ops=m.cost,
                terms=v.terms, digest=m.digest.hexdigest())


def ancestry(w, lang, r):
    @lru_cache(None)
    def line(p):
        x = w.vector(p)
        a = next((t for t in x if t), None)
        return tuple(v/a for v in x) if a else ()

    P = list(map(w.vector, r['prep']))
    assert span(P) == len(P)
    levels = [[P[0]]]
    checked, cuts, depths = [], {}, {0: 0}
    for i, s in enumerate(r['events'], 1):
        j, p, q = s['parent'], s['p'], s['q']
        assert p == r['prep'][j]+p[-1] == r['prep'][i] and q == r['tests'][i]
        residual = tuple(x-y for x, y in zip(P[i], mix(P[:i], s['c'])))
        assert all(not inner(w.vector(t, True), residual) for t in r['tests'][:i])
        delta = inner(w.vector(q, True), residual)
        assert delta and delta == s['actual']-s['forecast']
        k = len(p)
        while len(levels) < k:
            prev = levels[-1]
            nxt = prev.copy()
            for x in prev:
                for op in w.ops.values():
                    y = tuple(sum((QQ_I(b, c)*x[h] for h, b, c in row), Z) for row in op)
                    if span(nxt+[y]) > len(nxt):
                        nxt.append(y)
            levels.append(nxt)
        shortest = span(levels[k-1]+[P[i]]) > len(levels[k-1])
        lost = True
        if j:
            if j not in cuts:
                denied = line(r['prep'][j])
                _, cut = solve(w, lang, lambda term: line(term) == denied)
                assert all(line(term) != denied for term in cut['prep'])
                cuts[j] = cut
            cut = cuts[j]
            alt = [w.vector(word) for word in cut['prep']]
            lost = cut['status'] == 'open' and span(alt+[P[i]]) > span(alt)
        if shortest and lost and depths.get(j) == k-1:
            depths[i] = k
        checked.append(dict(parent=j, p=p, q=q, measured=str(s['actual']),
                            predicted=str(s['forecast']), delta=str(delta), reads=s['reads'],
                            ops=s['ops'], shortest=shortest, lost=lost, strict=i in depths))
    return dict(events=checked, cuts=cuts, depth=max(depths.values()))


def compare(w, languages, rules, audit):
    r, live = solve(w, languages['live'])
    result = dict(live=live, direct=previous(w, 'broad'))
    for tag, programs in rules.items():
        _, single = solve(w, languages[tag])
        result[tag] = single
        result['numeric'+tag] = numeric(w, programs)
    row = dict(arms=result, euclidean={k: covered(w, value) for k, value in languages.items()})
    if audit:
        row.update(ancestry(w, languages['live'], r))
    return row


def census():
    with (HERE/'energy_stream.jsonl').open() as f:
        bank = json.loads(next(f))
    books = {k: value['rules'] for k, value in bank.items()}
    assert all(proof(k, book) == LETTERS for k, book in books.items())
    rules = {k: numeric_rules(v) for k, v in books.items()}
    languages = {k: Language(v) for k, v in books.items()}
    languages['live'] = Language(*books.values())
    yield dict(choices=languages['live'].choices,
               inherited={k: data['training'] for k, data in bank.items()})
    for i, (regime, name, m) in enumerate(cases()):
        w = ep.Plant(m, None)
        paired = ep.Plant([shear(a) for a in m], None)
        original = compare(w, languages, rules, True)
        other = compare(paired, languages, rules, False)
        assert original['euclidean']['live'] == LETTERS
        assert original['arms']['live'] == other['arms']['live']
        yield dict(i=i, regime=regime, name=name, n=w.n, original=original, shear=other)
    ring, zero = ep.violation()
    yield dict(ring=compare(ring, languages, rules, True),
               zero=compare(zero, languages, rules, True))


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'skeleton_stream.jsonl'
    prior = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(prior):
                assert prior[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()
            if 'original' in row:
                z = row['original']['arms']['live']
                print(i, row['regime'], row['name'], row['n'], z['status'], z['lamp'],
                      row['original']['depth'], flush=True)
        assert i == 18 and len(prior) <= 19
    print('elapsed cpu peak KiB', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
