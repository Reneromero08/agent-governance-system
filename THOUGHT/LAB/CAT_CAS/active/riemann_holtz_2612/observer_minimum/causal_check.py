"""Replay local quartet states, causal collection and independent contact counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B causal_check.py
"""
import json
from pathlib import Path
from functools import reduce
from math import sqrt

import numpy as np
from causal import PORTS, SIZES, cubic, draw, tree
from preparation import CNOT, LEFT, RIGHT, U, V, gate, check
from hierarchy import exchange, basis


def quantum(n, p, phase):
    # Physical four-spin stations, leftmost bit of each is the contact register.
    state = np.zeros(1 << (4*n))
    state[0] = 1
    h = np.array([[1, 1], [1, -1]])/sqrt(2)
    state = gate(state, (0,), np.diag([1, phase]) @ h)
    contacts = [(4*a, 4*b) for layer in tree(n, p) for a, b in layer]
    for edge in contacts:
        state = gate(state, edge, CNOT)
    v = np.eye(4)[2]-np.array([0, -1, 1, 1])/sqrt(3)
    reflect = np.eye(4)-2*np.outer(v, v)/(v @ v)
    local = []
    for j in range(0, 4*n, 4):
        local.extend([((j, j+1), reflect), ((j, j+2), CNOT), ((j+1, j+3), CNOT),
                      ((j, j+1), LEFT), ((j+2, j+3), RIGHT)])
    for edge, matrix in local:
        state = gate(state, edge, matrix)
    check(state, (reduce(np.kron, [U]*n)+phase*reduce(np.kron, [V]*n))/sqrt(2))
    w, _ = basis(4*n, 2*n)
    check(np.linalg.norm(state[w]), 1)
    check(exchange(4*n, 0) @ state[w], 0)
    for edge, matrix in reversed(local):
        state = gate(state, edge, matrix.T)
    for skip in [None]+contacts:
        x = state
        for edge in reversed(contacts):
            if edge != skip:
                x = gate(x, edge, CNOT)
        x = gate(x, (0,), h)
        a, b = np.split(x, 2)
        check(a @ a - b @ b, phase if skip is None else 0)


def brute(edges, sample):
    # All enabled contacts per slot, including every redundant visit.
    seen = np.zeros(edges.shape[1], bool)
    seen[sample['root']] = True
    for t, expected in enumerate(sample['volume']):
        assert seen.sum() == expected
        seen |= seen[edges[t%3]]
    assert seen.all() or all(np.array_equal(seen, seen[a]) for a in edges)


def count(p, t):
    # Full subtree of one new nonroot. It can use at most p-1 child ports.
    nodes = [1]
    for r in range(1, t+1):
        nodes.append(1+sum(nodes[r-j] for j in range(1, min(p-1, r)+1)))
    return 1+sum(nodes[t-j] for j in range(1, min(p, t)+1))


def main():
    assert __debug__
    data = json.loads(Path(__file__).with_name('causal.json').read_text())
    for p in PORTS:
        v = data['opt'][str(p) if p else 'free']['growth']
        assert v == [count(p or 33, i) for i in range(33)]
    for n in range(2, 5):
        for p in PORTS[1:]:
            for s in (-1, 1):
                quantum(n, p, s)
    for n in SIZES[1:]:
        for j in range(3):
            a = draw(n, np.random.default_rng(215000+n+j))
            for sample in data['panels'][str(n)]['samples']:
                if sample['draw'] == j:
                    brute(a, sample)
    a = cubic()
    for sample in data['control']['samples']:
        brute(a, sample)
    print('24 quartet preparations, 48 lost return contacts, 78 causal histories passed')


if __name__ == '__main__':
    main()
