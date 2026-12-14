"""Compile dual proof pairings to necessary constraints on new maps.

FRAME: bridge
CONSTRUCTION INPUTS: labeled edges and input points, slot and basis changes
VERIFICATION INPUTS: the bounds and perfect matching checks below
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from collections import deque
from functools import reduce
from operator import xor


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def slot(j, v):
    return v << (4 * (j - 1)) if j else 0


def parts(w):
    tail = tuple((w >> (4*i)) & 15 for i in range(4))
    return (reduce(xor, tail),) + tail


def compile_edges(inputs, pairs):
    """Eliminate all dirty starts. All returned words must vanish together
    to replay this contradiction. Only a singleton gives a unary exclusion.
    """
    n = len(inputs)
    require(n > 0 and all(0 <= x < 16 for x in inputs)
            and inputs.count(15) % 2 == 1, "target parity")
    graph = [[] for _ in inputs]
    require(len(pairs) == 5, "call count")
    for j, edges in enumerate(pairs):
        require(sorted(k for e in edges for k in e) == list(range(n)), "pairing")
        for a, b in edges:
            diff = slot(j, inputs[a] ^ inputs[b])
            graph[a].append((b, diff))
            graph[b].append((a, diff))
    potential = {}
    residues = set()
    for root in range(n):
        if root in potential:
            continue
        potential[root] = 0
        todo = [root]
        while todo:
            a = todo.pop()
            for b, diff in graph[a]:
                value = potential[a] ^ diff
                if b not in potential:
                    potential[b] = value
                    todo.append(b)
                elif potential[b] != value:
                    residues.add(potential[b] ^ value)
    return sorted(residues)


def moves(w, fix_last=False):
    """Adjacent slot swaps, simultaneous adjacent bit swaps and one shear."""
    p = parts(w)
    for j in range(3 if fix_last else 4):
        d = p[j] ^ p[j+1]
        yield w ^ slot(j, d) ^ slot(j+1, d)
    for i in range(3):
        a = (w ^ (w >> 1)) & (0x1111 << i)
        yield w ^ a ^ (a << 1)
    yield w ^ ((w & 0x1111) << 1)


def expand(roots):
    """Executable retained exclusion mask. Any full input basis has odd
    target parity, even after a GL change that moves the all-ones point.
    """
    seen = set(roots)
    q = deque(seen)
    while q:
        for v in moves(q.popleft()):
            if v not in seen:
                q.append(v)
                seen.add(v)
    return seen


def learn(proofs, known=()):
    seen = set(known)
    additions = []
    for inputs, pairs in proofs:
        # Orbit transport uses each input exactly once.
        require(sorted(inputs) == list(range(16)), "cube coverage")
        word, = compile_edges(inputs, pairs)
        if word not in seen:
            orbit = expand([word])
            require(orbit.isdisjoint(seen), "partial orbit")
            additions.append([word, len(orbit)])
            seen.update(orbit)
    return seen, additions
