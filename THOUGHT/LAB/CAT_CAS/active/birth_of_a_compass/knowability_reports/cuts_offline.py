"""Post-census certificate extraction from historical data with no lamp interface.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_cuts.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, growing predictive rank from every cut of an internally detected error
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys

from audit_cuts import HERE, Language, solve, cases, ep, LETTERS, future, span, det
from cuts import inverse, apply, dot, unit
from skeleton_memory import first_contradiction


def paid_rows(cache, P, word):
    # The empty prefix belongs to P, so every eligible suffix is a cache key.
    rows, rhs, tests = [], [], []
    for q in cache:
        if word+q not in cache or not all(p+q in cache for p in P):
            continue
        v = [cache[p+q] for p in P]
        if span(rows+[v]) > len(rows):
            rows.append(v)
            tests.append(q)
            rhs.append(cache[word+q])
            if len(rows) == len(P):
                break
    return rows, rhs, tests


def extract(old):
    cache = old['cache']
    P, Q = list(old['prep']), list(old['tests'])
    issue = first_contradiction(old)
    assert issue
    print('first inconsistency', issue)
    word = issue[1]
    # A transition may become stale as new tests are installed.
    # Test all represented prefixes contributing to cuts of this error.
    x = unit(len(P), 0)
    found = False
    for i, a in enumerate(word):
        tail = word[i+1:]
        for j, v in enumerate(x):
            if not v:
                continue
            s = P[j]+a
            if any(p+tail not in cache for p in P+[s]):
                continue
            predicted = dot(old['edges'][j, a], [cache[p+tail] for p in P])
            if predicted == cache[s+tail]:
                continue
            rows = [[cache.get(p+q) for p in P+[s]] for q in Q+[tail]]
            if any(None in row for row in rows):
                continue
            if det(rows):
                print('rank witness', repr(s), repr(tail), str(det(rows)))
                P.append(s)
                Q.append(tail)
            else:
                print('stale transition', repr(P[j]), a, repr(tail))
            found = True
            break
        if found:
            break
        x = tuple(dot(x, row) for row in zip(*(old['edges'][j, a] for j in range(len(P)))))
    assert found
    edges, gaps = {}, []
    alternatives = 0
    for j, p in enumerate(P):
        for a in LETTERS:
            rows, rhs, tests = paid_rows(cache, P, p+a)
            if len(rows) < len(P):
                gaps.append((p, a, len(rows)))
            else:
                edges[j, a] = apply(inverse(rows), rhs)
                alternatives += any(p+a+q not in cache for q in Q)
    print('rank', len(P), 'edges', len(edges), 'alternate panels needed', alternatives, 'gaps', gaps)
    if gaps:
        return None
    r = dict(status='certified', prep=P, tests=Q, edges=edges, cache=cache)
    assert first_contradiction(r) is None
    return r


def main():
    with (HERE/'energy_stream.jsonl').open() as f:
        books = {k: Language(info['rules']) for k, info in json.loads(next(f)).items()}
    rows = [json.loads(line) for line in (HERE/'skeleton_stream.jsonl').read_text().splitlines()]
    w = ep.Plant(list(cases())[13][2], None)
    for key, lang in books.items():
        old, original = solve(w, lang)
        assert original == rows[14]['original']['arms'][key]
        print(key, len(old['cache']), original['digest'])
        r = extract(old)
        if r is not None:
            print('external hidden verification', future(w, r, True))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
