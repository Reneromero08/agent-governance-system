"""Audit complete trees with direct images and all common-probe replacements.

FRAME: readout
OFF-FRAME: one-bit access to a persistent anonymous Lab map
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_facet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, autonomous measurement synthesis from failed separation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software readout with a persistent route and exact replies
"""
from collections import Counter
from math import comb

from facet import binary, lower
from geometry import move


def free(n):
    if n < 2:
        return 0
    d = n.bit_length()-1
    return n*d+2*(n-2**d)


def bound(n, cap):
    # Independent capacity relaxation by peeling full batches.
    total = 0
    while n > 2*cap:
        total += n+free(cap)
        n -= cap
    return total+free(n)


def fixed(n, ones):
    for d in range((n-1).bit_length(), n+1):
        rest, weight = n, 0
        for i in range(d+1):
            q = min(rest, comb(d, i))
            weight += i*q
            rest -= q
        if weight <= d*ones:
            return d
    raise AssertionError('fixed bound')


def direct(family):
    # Each source mask is actually transported, independently of the
    # singleton-join implementation. Pack one bitset per output site.
    table = {}
    for mask in range(1, 2048):
        if mask.bit_count() > 4:
            continue
        sources = tuple(i for i in range(11) if mask >> i & 1)
        columns = [0]*11
        for r, row in enumerate(family):
            for i in sources:
                columns[row[i]] |= 1 << r
        for j, bits in enumerate(columns):
            table[j, mask] = bits
    return table


def floors(n, table):
    cap = max(v.bit_count() for (j, mask), v in table.items() if mask.bit_count() == 1)
    assert all(v.bit_count() == mask.bit_count()*cap for (j, mask), v in table.items())
    assert all(free(k) == binary(k) for k in range(n+1))
    for c in range(1, 4*cap+1):
        assert all(lower(k, c) == bound(k, c) for k in range(n+1))
    # The very first observation comes in indivisible multiples of cap.
    arities = {}
    for size in range(1, 5):
        arities[str(size)] = n+min(bound(a*cap, size*cap)+bound(n-a*cap, size*cap)
                                   for a in range(1, size+1))
    return dict(unrestricted=free(n), capacity=cap, arities=arities,
                fixed_min=fixed(n, 4*cap), max_call_floor=(n-1).bit_length())


def audit(family, table, tree, stats, detailed):
    n = len(family)
    chain, depth, wires = Counter(), Counter(), Counter()
    evidence = {}
    replies = []
    # Return the exact sum of remaining calls and the successive forced
    # nodes below the cut. Child totals remain tradable on each audit.
    def visit(node, ids, path):
        m = ids.bit_count()
        if m == 1:
            row = family[ids.bit_length()-1]
            assert node == [1 << row.index(j) for j in range(11)]
            depth[len(path)] += 1
            replies.extend(map(int, path))
            return 0
        assert len(node) == 4
        j, mask, yes, no = node
        wires[mask.bit_count()] += m
        a = ids & table[j, mask]
        b = ids ^ a
        assert a and b
        left = visit(yes, a, path+'1')
        right = visit(no, b, path+'0')
        u, v = a.bit_count(), b.bit_count()
        if min(u, v) > 1:
            # Give the old reply back right after installing one common
            # question. All future levels may even ask arbitrary cuts.
            def price(x, y):
                return m+free(x)+free(u-x)+free(y)+free(v-y)
            choice = min((price(x, y), out, src, x, y)
                         for (out, src), col in table.items()
                         for x, y in [((a & col).bit_count(), (b & col).bit_count())])
            separate = m+free(u//2)+free((u+1)//2)+free(v//2)+free((v+1)//2)
            assert separate == free(u)+free(v) <= left+right
            if choice[0] > left+right:
                assert yes[:2] != no[:2]
                evidence[path] = [u, v, left+right, list(choice), yes[:2], no[:2], separate]
        return m+left+right

    total = visit(tree, (1 << n)-1, '')
    bits, receipt = move(bytes(replies))
    assert receipt['restored'] and bits == bytes(replies)
    assert stats['calls'] == total == len(bits)
    assert stats['activations'] == sum(a*k for a, k in wires.items())
    assert stats['height'] == max(depth)
    assert sum(depth.values()) == n

    def paths(node, path, current, high):
        if len(node) == 11:
            chain[high] += 1
            return
        current = current+1 if path in evidence else 0
        for sign, child in zip('10', node[2:], strict=True):
            paths(child, path+sign, current, max(current, high))

    paths(tree, '', 0, 0)
    out = dict(depth=sorted(depth.items()), lengths=sorted(wires.items()),
               forced=len(evidence), longest=max(chain), chains=sorted(chain.items()),
               linked=sum(c for k, c in chain.items() if k >= 2))
    if detailed:
        out['evidence'] = evidence
    return out
