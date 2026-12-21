"""Counterexamples to geometric identification from return records.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B echo_check.py
"""
from itertools import combinations, permutations
from math import comb
import json
from pathlib import Path

import numpy as np
from echo_dimension import blind, check, control, diffusion, echoes, passes


def rooted_pair(switch):
    # Six left sites: root, other hub and four switchable sites.
    # The six right sites are labels for the unordered pairs of the four.
    mask = np.zeros((6, 6), int)
    for r, pair in enumerate(combinations(range(4), 2)):
        mask[int(0 not in pair), r] = 1
        for i in range(4):
            mask[i+2, r] = int((i in pair) != switch)
    assert np.all(mask.sum(0) == 3) and np.all(mask.sum(1) == 3)
    # Find three matching colors, then align labels at the root.
    edges = np.empty((3, 12), int)
    for color in range(3):
        matching = next(q for q in permutations(range(6)) if all(mask[i, j]
                        for i, j in enumerate(q)))
        for i, j in enumerate(matching):
            mask[i, j] = 0
            edges[color, i], edges[color, j+6] = j+6, i
    return edges[np.argsort(edges[:, 0])]


def adjacency(edges):
    m = np.zeros((12, 12), int)
    m[np.arange(12), edges] = 1
    return m


def pair_test():
    left, right = rooted_pair(False), rooted_pair(True)
    a, b = adjacency(left), adjacency(right)
    assert np.array_equal(left[:, 0], right[:, 0])
    q = 2*np.eye(12, dtype=int)
    q[2:6, 2:6] = 1-2*np.eye(4, dtype=int)
    assert np.array_equal(q @ q, 4*np.eye(12, dtype=int))
    assert np.array_equal(q @ a @ q, 4*b)
    # Exact scaled amplitudes on all port pairs, with and without absorption.
    for monitored in (True, False):
        out = []
        for graph in (left, right):
            y = np.zeros((3, 3, 12), dtype=object)
            y[:, :, 0] = np.eye(3, dtype=int)
            vals = []
            for t in range(64):
                y = (2*np.ones((3, 3), int)-3*np.eye(3, dtype=int)) @ y
                y = np.take_along_axis(y, graph[None, :, :], axis=2)
                vals.append(y[:, :, 0].copy())
                if monitored:
                    y[:, :, 0] = 0
            out.append(np.stack(vals))
        assert np.array_equal(*out)
    check(diffusion(left, 0), diffusion(right, 0))
    shells = [int(np.count_nonzero((x @ x)[0])-1) for x in (a, b)]
    assert shells == [4, 3]
    print('Root degree 3, second shells', shells, 'identical return matrices')


def slab_test():
    # Only the final period differs. The root faces along the third axis.
    short, long = control((11, 11, 5)), control((11, 11, 13))
    perm = np.random.default_rng(282011).permutation(short.shape[1])
    relabeled = np.empty_like(short)
    relabeled[:, perm] = perm[short]
    check(diffusion(short, 2), diffusion(relabeled, perm[2]))
    check(np.stack(echoes(short, 2, 32)), np.stack(echoes(relabeled, perm[2], 32)))
    funcs = [lambda graph: diffusion(graph, 2, 24)[0],
             lambda graph: echoes(graph, 2, 24)[0]]
    for fun in funcs:
        delta = np.abs(fun(short)-fun(long)).reshape(25, -1).max(axis=1)
        first = int(np.flatnonzero(delta > 1e-12)[0])
        assert first == 10
        print('First slab discrepancy', first, 'max at that time', delta[first])


def weighted_check():
    # Enumerate every site of a sufficient tree prefix for 16 steps.
    def walk(b):
        parent, depth = [-1], [0]
        start = 0
        for r in range(16):
            children = b if (r+1) & r == 0 else 1
            end = len(parent)
            for i in range(start, end):
                parent.extend([i]*children)
                depth.extend([r+1]*children)
            start = end
        par = np.array(parent[1:])
        levels = np.array(depth)
        inward = levels/(4*(levels+1))
        outward = .5-inward
        split = outward[par]/np.bincount(par)[par]
        x = np.zeros(len(parent))
        x[0] = 1
        hits = []
        for _ in range(16):
            y = .5*x+np.bincount(par, weights=x[1:]*inward[1:], minlength=len(x))
            y[1:] += split*x[par]
            check(x.sum(), y.sum())
            hits.append(y[0])
            y[0] = 0
            x = y
        return hits

    # Catalan numerators have denominator 4**t. Recover first returns exactly.
    u = [comb(2*t+2, t+1)//(t+2) for t in range(513)]
    first = [0]
    for t in range(1, 513):
        first.append(u[t]-sum(first[j]*u[t-j] for j in range(1, t)))
        assert first[-1] > 0
    f = np.array([x/4**i for i, x in enumerate(first)])
    for b in (1, 2, 4, 8):
        check(np.array(walk(b)), f[1:17])
    result, slopes = blind(f, 1)
    check(result[0], np.array([x/4**i for i, x in enumerate(u)]))
    assert passes(slopes, 3)[0]
    print('Common slopes at four growth dimensions', slopes[0])


def main():
    assert __debug__
    pair_test()
    slab_test()
    weighted_check()
    data = json.loads(Path(__file__).with_name('echo_dimension.json').read_text())
    for row in data['cases']:
        u, slopes = blind(np.array(row['first']), 1)
        check(u[0], np.array(row['unrestricted']))
        assert np.max(abs(slopes[0]-row['slopes'])) < 1e-6
        assert passes(slopes, 3)[0] == row['three']
    print('Blinded ledger check passed')


if __name__ == '__main__':
    main()
