"""Infer possible bijections and invisible probability changes from unordered images.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from collections import defaultdict
from itertools import combinations

import numpy as np


def masks(n, k):
    return sorted(sum(1 << j for j in a) for a in combinations(range(n), k))


def sites(mask):
    return tuple(j for j in range(mask.bit_length()) if mask >> j & 1)


def candidates(n, supports):
    # Assign the most constrained name first. Close a constraint when
    # its last argument is named. No order on either dial is supplied.
    scope = {s: sites(s) for s in supports}
    order = sorted(range(n), key=lambda j: sum(len(supports[s]) for s in scope if j in scope[s]))
    tests = [[] for j in order]
    for key in sorted(scope, key=lambda x: len(supports[x])):
        group = scope[key]
        x = max(group, key=order.index)
        tests[x].append((tuple(y for y in group if y != x), set(supports[key])))
    answer, image = [], [0]*n

    def extend(depth, used):
        if depth == n:
            answer.append(tuple(v.bit_length()-1 for v in image))
            return
        i = order[depth]
        checks = [(sum(image[q] for q in earlier), targets) for earlier, targets in tests[i]]
        for j in range(n):
            bit = 1 << j
            if used & bit:
                continue
            if all((known | bit) in targets for known, targets in checks):
                image[i] = bit
                extend(depth+1, used | bit)

    extend(0, 0)
    return sorted(answer)


def image_table(n, family):
    # Rows are input masks. Columns are candidate bijections.
    values = 1 << np.array(family, dtype=np.int64)
    table = np.zeros((1 << n, len(family)), dtype=np.int64)
    for s in range(1, 1 << n):
        bit = s & -s
        table[s] = table[s ^ bit]+values[:, bit.bit_length()-1]
    return table


def fibers(images):
    by_output = defaultdict(list)
    for j, t in enumerate(images):
        by_output[int(t)].append(j)
    return dict(by_output)


def alternating(size, edges):
    # A measured cell with exactly two causes fixes their sum.
    adj = [set() for _ in range(size)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    signs = [0]*size
    components = []
    for i in range(size):
        if signs[i]:
            continue
        signs[i] = 1
        group = [i]
        for a in group:
            for b in sorted(adj[a]):
                if not signs[b]:
                    signs[b] = -signs[a]
                    group.append(b)
                elif signs[b] == signs[a]:
                    raise ValueError("An odd cycle pins a coordinate")
        components.append(group)
    basis = np.zeros((size, len(components)), dtype=np.int64)
    for i, group in enumerate(components):
        for j in group:
            basis[j, i] = signs[j]
    return basis


def kernel(table, measured):
    equations = set()
    for s in measured:
        equations.update(tuple(row) for row in fibers(table[s]).values())
    edges = sorted(v for v in equations if len(v) == 2)
    basis = alternating(table.shape[1], edges)
    # The graph gives an upper bound. Attain it only when every other
    # equality including normalization vanishes on the candidate space.
    if basis.sum(axis=0).any() or any(basis[list(q)].sum(axis=0).any() for q in equations):
        raise ValueError("Additional equations constrain the graph directions")
    return basis, edges, sorted(equations)


def response(images, basis):
    labels, inverse, mass = np.unique(images, return_inverse=True, return_counts=True)
    change = np.zeros((len(labels), basis.shape[1]), dtype=np.int64)
    np.add.at(change, inverse, basis)
    return labels, mass, change


def exact_rank(matrix):
    # Fraction-free row elimination on small integer matrices.
    if not matrix.any():
        return 0
    a = matrix.astype(object)
    k = 0
    for j in range(a.shape[1]):
        pivots = np.flatnonzero(a[k:, j])
        if len(pivots):
            r = k+int(pivots[0])
            a[[r, k]] = a[[k, r]]
            rows = k+1+np.flatnonzero(a[k+1:, j])
            a[rows] = a[rows]*a[k, j]-a[rows, j, None]*a[k]
            k += 1
    return k


def design(n, table, basis, full=False):
    # Integer rank is the number of unknown directions visible in
    # the exact response distribution. Norm is a tie breaker.
    menu = {}
    for k in range(1, n+1):
        for s in masks(n, k):
            _, _, a = response(table[s], basis)
            menu[s] = (exact_rank(a), int((a*a).sum()))
        if not full and any(r == basis.shape[1] for r, _ in menu.values()):
            break
    best = max(menu, key=lambda s: (menu[s][0], -s.bit_count(), menu[s][1], -s))
    return best, menu
