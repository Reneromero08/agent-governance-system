"""Ask what could change while preserving every success.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_challenge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge successful beliefs before relying on them
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation model and exact audit bounds only
"""
from functools import lru_cache
from heapq import heapify, heappop, heappush
from itertools import combinations


def challenge(prediction, history, goals):
    """Only successful input sets, a predicted bijection and requested indices."""
    n = len(prediction)
    assert len(set(prediction)) == n
    pairs = list(combinations(range(n), 2))

    def images(row, test):
        return frozenset(row[i] for i in test)

    past = [images(prediction, q) for q in history]
    expected = [images(prediction, q) for q in pairs]
    risk = set()
    wanted = harmless = 0
    breaks = [0] * len(pairs)
    for k, (a, b) in enumerate(pairs):
        alt = list(prediction)
        alt[a], alt[b] = alt[b], alt[a]
        if any(images(alt, q) != v for q, v in zip(history, past)):
            continue
        changed = {i for i in goals if alt[i] != prediction[i]}
        risk.update(changed)
        if changed:
            wanted |= 1 << k
        else:
            harmless |= 1 << k
        for j, q in enumerate(pairs):
            if images(alt, q) != expected[j]:
                breaks[j] |= 1 << k

    def plan(forbidden):
        # Branch on one surviving objection. Every certificate must meet it.
        usable = [(q, mask) for q, mask in zip(pairs, breaks)
                  if mask & wanted and not mask & forbidden]

        @lru_cache(None)
        def cover(left):
            if not left:
                return ()
            pivot = left & -left
            choices = []
            for q, mask in usable:
                if mask & pivot:
                    tail = cover(left & ~mask)
                    if tail is not None:
                        choices.append((q,) + tail)
            return min(choices, key=lambda seq: (len(seq), seq), default=None)

        return cover(wanted)

    return risk, plan(0), plan(harmless)


def construct(n, history, goals):
    """Separate analytic construction for scaling. No permutation search."""
    if n < 3:
        raise ValueError('need a third position')
    signatures = [[] for _ in range(n)]
    for j, test in enumerate(history):
        for i in test:
            signatures[i].append(j)
    cells = {}
    for i, sig in enumerate(signatures):
        cells.setdefault(tuple(sig), []).append(i)
    goals = set(goals)
    heap = []
    for block in cells.values():
        need = [i for i in block if i in goals][:len(block)-1]
        if need:
            heap.append((-len(need), block[0], need))
    heapify(heap)
    edges = []
    while len(heap) > 1:
        two = [heappop(heap), heappop(heap)]
        edges.append(tuple(row.pop() for _, _, row in two))
        for k, tag, row in two:
            if row:
                heappush(heap, (k+1, tag, row))
    if heap:
        row = heap[0][2]
        while len(row) >= 3:
            a, b, c = row.pop(), row.pop(), row.pop()
            edges.extend(((a, b), (b, c)))
        if len(row) == 2:
            anchor = next(i for i in range(n) if i not in row)
            edges.extend((i, anchor) for i in row)
        elif row:
            # A different class or an already tested vertex distinguishes
            # the other endpoint. A lone single-class request needs care.
            a = row[0]
            anchor = next((i for i in range(n) if signatures[i] != signatures[a]), None)
            if anchor is not None:
                edges.append((a, anchor))
            elif edges:
                edges.append((a, edges[0][0]))
            else:
                # No anchor exists. A complement works only for n=3.
                rest = [i for i in range(n) if i != a]
                if n == 3:
                    edges.append(tuple(rest))
                else:
                    edges.extend(((a, rest[0]), (a, rest[1])))
    return edges
