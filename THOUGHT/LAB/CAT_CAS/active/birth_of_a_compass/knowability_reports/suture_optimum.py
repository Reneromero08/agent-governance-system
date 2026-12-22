"""Find the optimal external path length and check every compiled decision.

FRAME: readout
OFF-FRAME: anonymous streaming syntax repair on two software parsers
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_suture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use corrections as experiments behind an earlier failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software syntax channels, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from math import factorial
from time import process_time
import sys

from audit_graft import ROOT, digest, open_record, pack, seal
from suture import mismatch

PIN = '703a5fa608fb7d4ecce4ab55f2fc6fa6f4b2ea3abac5216a760e7e22d6e38c1f'
START = process_time()
states = 0


class Limit(Exception):
    pass


def reduce_routes(routes):
    # Every remaining possibility is a perfect matching. Omit forced
    # positions and normalize interchangeable names by their incidences.
    groups = [set(col) for col in zip(*routes, strict=True)]
    pos = [j for j, g in enumerate(groups) if len(g) > 1]
    names = sorted({a for j in pos for a in groups[j]})
    cols = sorted((sum(1 << i for i, j in enumerate(pos) if a in groups[j]), a)
                  for a in names)
    assert len(cols) == len(pos)
    return tuple(c for c, a in cols), tuple(a for c, a in cols), pos


def matchings(cols):
    def walk(p):
        if len(p) == len(cols):
            yield p
        else:
            for s, c in enumerate(cols):
                if c >> len(p) & 1 and s not in p:
                    yield from walk(p+(s,))
    return tuple(walk(()))


def masks(cols):
    # Column permutations on identical supports preserve the whole game.
    # Keep one subset for each multiset and its binary complement.
    total = Counter(cols)
    for mask in range(1, 1 << len(cols)):
        if any(a == b and (mask >> i) & 3 == 2
               for i, (a, b) in enumerate(zip(cols, cols[1:]))):
            continue
        yes = Counter(v for i, v in enumerate(cols) if mask >> i & 1)
        if sorted(yes.elements()) <= sorted((total-yes).elements()):
            yield mask


@lru_cache(None)
def solve(cols):
    global states
    if not cols:
        return 0, 0, 0, 1
    if states >= 100000 or process_time()-START >= 180:
        raise Limit
    states += 1
    routes = matchings(cols)
    n = len(cols)

    def rest(group):
        if len(group) == 1:
            return 0
        value, _, _, count = solve(reduce_routes(group)[0])
        assert count == len(group)
        return value

    def path(group, at):
        # Loss if continuing with an exact guess through this group.
        # The first mismatch on the other side starts a new submission.
        if len(group) == 1:
            return 0, 0
        if at == n:
            return rest(group), 0
        left, right = [], []
        for r in group:
            (right if x >> r[at] & 1 else left).append(r)
        if not left or not right:
            val, y = path(group, at+1)
            return val, y | (int(bool(right)) << at)
        a, u = path(left, at+1)
        b, v = path(right, at+1)
        return min((a+rest(right), u), (b+rest(left), v | (1 << at)))

    best = None
    for x in masks(cols):
        # An uninformative query leaves the very same belief.
        if not any(len({(x >> i) & 1 for i, c in enumerate(cols) if c >> j & 1}) > 1
                   for j in range(n)):
            continue
        val, y = path(routes, 0)
        entry = (len(routes)+val, x, y, len(routes))
        best = min(best, entry) if best else entry
    assert best
    return best


def deploy(routes, prefix, steps):
    if len(routes) == 1:
        return Counter({len(prefix): 1})
    cols, names, pos = reduce_routes(routes)
    target, x, y, count = solve(cols)
    assert count == len(routes)
    payload = tuple((x >> names.index(a)) & 1 if a in names else 0
                    for a in range(len(routes[0])))
    guess = tuple((y >> pos.index(j)) & 1 if j in pos else 0
                  for j in range(len(payload)))
    groups = {}
    for r in routes:
        e = mismatch(tuple(payload[i] for i in r), guess)
        groups.setdefault(e, []).append(r)
    assert len(groups) > 1
    steps.append([prefix, payload, guess, count, target])
    dist = Counter()
    for e, group in sorted(groups.items()):
        dist.update(deploy(group, prefix+[e], steps))
    assert sum((d-len(prefix))*c for d, c in dist.items()) == target
    return dist


def raw(n):
    # No column quotient, no trie recursion, all forecast words.
    words = list(product(range(2), repeat=n))
    routes = list(permutations(range(n)))
    questions = set()
    for w in words:
        outputs = [tuple(w[i] for i in r) for r in routes]
        for p in words:
            groups = {}
            for i, y in enumerate(outputs):
                e = mismatch(y, p)
                groups[e] = groups.get(e, 0) | (1 << i)
            questions.add(tuple(sorted(groups.values())))

    @lru_cache(None)
    def optimum(S):
        if S.bit_count() < 2:
            return 0
        return S.bit_count()+min(sum(optimum(S & g) for g in q) for q in questions
                                 if all(S & g != S for g in q))
    return optimum((1 << len(routes))-1)

def static(raw_tree, n):
    routes = tuple(permutations(range(n)))
    trace = raw_tree['live']
    counts = Counter()
    examples = {}
    for r, history in zip(routes, trace['traces'], strict=True):
        assert len(history) == n-1
        run = high = 0
        for t, (idx, e) in enumerate(history):
            x, y = trace['events'][idx][:2]
            assert x == [int(a == n-1-t) for a in range(n)] and not any(y)
            assert e == r.index(n-1-t)
            # Previously unresolved slots are exactly 0..n-1-t. A new
            # guaranteed test arises iff the last error was the first
            # unresolved position at the time it was made.
            hit = str(idx) in trace['links']
            if t:
                past = history[t-1][1]
                assert hit == (past == min(r.index(a) for a in range(n-t+1)))
            run = run+1 if hit else 0
            high = max(high, run)
        counts[high] += 1
        examples.setdefault(high, (r, [e for _, e in history]))
    assert counts[n-2] == 2
    return dict(depth=sorted(counts.items()), example=examples[n-2])


def main(mode):
    assert __debug__ and mode in ('check', 'record')
    studies = open_record((ROOT/'suture.holo').read_bytes(), PIN, 'compass.suture.v1')['trees']
    report = {}
    for n in range(2, 7):
        row = report[str(n)] = {}
        if n >= 5:
            row['fixed'] = static(studies[['suture-json-five', 'suture-xml-six'][n-5]], n)
        try:
            value, x, y, count = solve(((1 << n)-1,)*n)
            assert count == factorial(n)
            if n <= 4:
                assert raw(n) == value
            steps = []
            dist = deploy(tuple(permutations(range(n))), [], steps)
            row.update(total=value, worst=max(dist), distribution=sorted(dist.items()), states=states)
            print(n, row, 'cpu', process_time()-START, flush=True)
            row['steps'] = steps
        except Limit:
            print('incomplete', n, states, flush=True)
            row['incomplete'] = True
            break
    seal('suture_optimum.json', pack(report)+b'\n', mode == 'record')


if __name__ == '__main__':
    main(sys.argv[1])
