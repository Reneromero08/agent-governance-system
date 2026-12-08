"""e35_instances.py - the public instance generator for E35.

FRAME: bridge

CONSTRUCTION INPUTS: size, topology mode, seed.

VERIFICATION INPUTS: none. The generator returns public couplings and nothing else;
there is no solution field, so there is nothing to verify against here. The cell's
null and estimator agreement are the verification, and they live in E35_join.py.

Public parameters only: size, topology mode, seed. It never receives a hidden
parameter and never returns one. The answer-cache exclusion is structural: there is
no field for a solution in anything this module returns.

The couplings are the same object the solver gets. Nothing here is derived from a
ground state, a period, or an assignment.
"""
from __future__ import annotations

import hashlib

import numpy as np

SIZE = 80


def ring_edges(size: int = SIZE) -> list[tuple[int, int]]:
    return [(i, (i + 1) % size) for i in range(size)]


def random_two_regular(size: int = SIZE, seed: int = 7) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(size)
    edges: set[tuple[int, int]] = set()
    for i in range(size):
        j = int(perm[i])
        if j == i:
            j = (j + 1) % size
        edges.add((min(i, j), max(i, j)))
    # a permutation's undirected closure can have fewer than `size` edges; top up
    third = 2
    while len(edges) < size:
        i = len(edges) % size
        j = (i + third) % size
        edges.add((min(i, j), max(i, j)))
        third += 1
    return sorted(edges)


def topology(mode: str, size: int = SIZE, seed: int = 7) -> list[tuple[int, int]]:
    if mode == "rand2reg":
        return random_two_regular(size, seed)
    return ring_edges(size)


def weights(mode: str, size: int = SIZE, seed: int = 7) -> np.ndarray:
    """One coupling per edge, in topology(mode) order. Public data only."""
    n_edges = len(topology(mode, size, seed))
    rng = np.random.default_rng(seed + 1)
    if mode == "fm":
        return np.ones(n_edges)
    if mode == "defect":
        w = np.ones(n_edges)
        w[-1] = -1.0
        return w
    if mode == "random20":
        w = np.ones(n_edges)
        idx = rng.choice(n_edges, size=max(1, n_edges // 5), replace=False)
        w[idx] = -1.0
        return w
    if mode == "rand2reg":
        return rng.choice([-1.0, 1.0], size=n_edges)
    if mode == "null":
        return np.zeros(n_edges)
    raise ValueError(mode)


def coupling_matrix(mode: str, size: int = SIZE, seed: int = 7) -> np.ndarray:
    edges = topology(mode, size, seed)
    vals = weights(mode, size, seed)
    mat = np.zeros((size, size))
    for (i, j), val in zip(edges, vals):
        mat[i, j] = mat[j, i] = val
    return mat


def digest(arrays) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(np.asarray(arr)).tobytes())
    return h.hexdigest()


MODES = ("fm", "defect", "random20", "rand2reg", "null")
