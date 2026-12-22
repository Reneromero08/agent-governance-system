"""Check optimal prices and reconstruct alternatives at the intervened cuts.

FRAME: readout
OFF-FRAME: one-bit access to a persistent anonymous Lab map
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error facet_proof.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, autonomous measurement synthesis from failed separation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software readout with a persistent route and exact replies
"""
from itertools import combinations
import json
import sys
from time import process_time

from audit_graft import ROOT, open_record, pack, seal

PIN = '0a479d044e2ab7f953ee18058e5ecc6abb53f44714491d7b7ce8b822de14b69b'
START = process_time()


def h(n):
    if n < 2:
        return 0
    d = (n-1).bit_length()
    return (d+1)*n-2**d


def stride(inverses):
    for a, b in combinations(range(11), 2):
        assert {(r[a], r[b]) for r in inverses} == {
            (u, v) for u in range(11) for v in range(11) if u != v}
    floor = [0]
    for s in range(1, 12):
        n = 10*s
        next_cost = [floor[k]+floor[s-k] for k in range(1, min(5, s))]
        # The first probe defines the receiver. Before any restriction
        # every choice is covered by the same-receiver recurrence above.
        for k in range(1, 5) if s < 11 else ():
            for overlap in range(max(0, k+s-11), min(k, s)+1):
                left = k*s-overlap
                if 0 < left < n:
                    next_cost.append(h(left)+h(n-left))
        floor.append(n+min(next_cost))
    assert floor[3] == 150 and floor[7] == 436
    return floor


def tables(rows):
    inverse = [tuple(r.index(i) for i in range(11)) for r in rows]
    queries = {}
    for j in range(11):
        columns = [sum(1 << k for k, r in enumerate(inverse) if r[j] == i) for i in range(11)]
        for k in range(1, 5):
            for p in combinations(range(11), k):
                queries[j, sum(1 << i for i in p)] = sum(columns[i] for i in p)
    cap = len(rows)//11
    assert all(c.bit_count() == m.bit_count()*cap for (_, m), c in queries.items())
    n = len(rows)
    floor = n+min(h(k*cap)+h(n-k*cap) for k in range(1, 5))
    extra = []
    if n == 110:
        extra = stride(inverse)
        floor = extra[-1]
    return queries, floor, extra


class Limit(Exception):
    pass


def cuts(rows, tree, ledger):
    n = len(rows)
    table, floor, extra = tables(rows)
    tests = {}

    def price(node, ids, path):
        if len(node) == 11:
            assert ids.bit_count() == 1
            return 0
        j, mask, yes, no = node
        a = ids & table[j, mask]
        b = ids ^ a
        assert a and b
        u = price(yes, a, path+'1')
        v = price(no, b, path+'0')
        if u and v:
            tests[path] = a, b, u, v
        total = ids.bit_count()+u+v
        return total

    assert price(tree, (1 << n)-1, '') == floor == ledger['calls']
    memo, nodes, pending = {}, {}, set()
    operations = list(table.items())

    def build(ids, budget):
        # Return a certificate key for a tree with at most this price.
        m = ids.bit_count()
        if budget < h(m):
            return None
        if m == 1:
            return -ids.bit_length()
        key = ids, budget
        if key in memo:
            return memo[key]
        if len(memo)+len(pending) >= 30000 or process_time()-START >= 180:
            raise Limit
        pending.add(key)
        opts, seen = [], set()
        for action, col in operations:
            a = ids & col
            b = ids ^ a
            if not a or not b or a in seen:
                continue
            seen.update((a, b))
            u = a.bit_count()
            v = m-u
            spare = budget-m-h(u)-h(v)
            if spare >= 0:
                opts.append((abs(u-v), action, a, b, h(u), h(v), spare))
        result = None
        for _, action, a, b, l, r, gap in sorted(opts):
            for d in range(gap+1):
                yes = build(a, l+d)
                if yes is not None:
                    no = build(b, r+gap-d)
                    if no is not None:
                        result = len(nodes)
                        nodes[result] = [*action, yes, no]
                        break
            if result is not None:
                break
        memo[key] = result
        pending.remove(key)
        return result

    def joint(a, b, u, v):
        na, nb = a.bit_count(), b.bit_count()
        opts, seen = [], set()
        for action, col in operations:
            x, y = a & col, b & col
            if (x, y) in seen or x in (0, a) or y in (0, b):
                continue
            # Same branch split up to independent local output names.
            seen.update((l, r) for l in (x, a ^ x) for r in (y, b ^ y))
            p, q = x.bit_count(), y.bit_count()
            if na+h(p)+h(na-p) <= u and nb+h(q)+h(nb-q) <= v:
                opts.append((abs(na-2*p)+abs(nb-2*q), action, x, y))
        for _, action, x, y in sorted(opts):
            children = []
            for parent, positive, allowance in ((a, x, u), (b, y, v)):
                neg = parent ^ positive
                available = allowance-parent.bit_count()
                for d in range(h(positive.bit_count()), available-h(neg.bit_count())+1):
                    t = build(positive, d)
                    if t is not None:
                        f = build(neg, available-d)
                        if f is not None:
                            children.extend([t, f])
                            break
                else:
                    break
            if len(children) == 4:
                return [*action, *children]
        return None

    def replay(pointer, ids):
        if pointer < 0:
            assert ids == 1 << (-pointer-1)
            return 0
        j, m, yes, no = nodes[pointer]
        a = ids & table[j, m]
        assert 0 < a < ids
        return ids.bit_count()+replay(yes, a)+replay(no, ids ^ a)

    forced, saved = [], {}
    for path in sorted(tests, key=lambda s: (len(s), s)):
        a, b, u, v = tests[path]
        try:
            if process_time()-START >= 180:
                raise Limit
            plan = joint(a, b, u, v)
        except Limit:
            break
        if plan is None:
            forced.append(path)
        else:
            saved[path] = plan
            j, m, *ptr = plan
            for ids, budget, z in ((a, u, 0), (b, v, 2)):
                x = ids & table[j, m]
                assert 0 < x < ids
                assert ids.bit_count()+replay(ptr[z], x)+replay(ptr[z+1], ids ^ x) == budget
    unknown = sorted(tests.keys()-saved.keys()-set(forced))
    assert ledger['evidence'].keys() <= set(forced) | set(unknown)
    assert not set(ledger['evidence']) & saved.keys()
    linked = [s for s in forced if s and s[:-1] in forced]
    print(n, 'price', floor, 'states', len(memo), 'shared', len(saved), 'unknown', len(unknown),
          'forced', forced, 'successive', linked, 'stride', extra, flush=True)
    return dict(price=floor, stride=extra, forced=forced, successive=linked,
                unknown=unknown, shared=saved, nodes=list(nodes.values()), states=len(memo))


def main(mode):
    assert __debug__ and mode in ('record', 'check')
    panels = open_record((ROOT/'facet.holo').read_bytes(), PIN, 'compass.facet.v1')['panels']
    ledger = json.loads((ROOT/'facet_ledger.json').read_bytes())
    result = {}
    for name, case in sorted(panels.items()):
        arms = case['programs']
        assert arms['live'] == arms['balance'] == arms['inherited']
        result[name] = cuts(case['rows'], arms['live'], ledger[name]['arms']['live'])
    print('cpu', process_time()-START)
    seal('facet_certificates.json', pack(result)+b'\n', mode == 'record')


if __name__ == '__main__':
    main(sys.argv[1])
