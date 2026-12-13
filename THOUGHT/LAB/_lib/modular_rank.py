"""Prime-field rank for integer measurement tables, including exact counts."""
from math import isqrt
from operator import index

import numpy as np


def rank_mod(matrix, prime=1_000_003):
    """Return rank over F_p, a lower bound on rational rank.

    Reduce arbitrary-size integers before narrowing, as in Lost Origin.
    Bound the modulus so vectorized elimination cannot overflow int64.
    """
    p = index(prime)
    if not 2 <= p <= isqrt(2**63 - 1) or any(p % d == 0 for d in range(2, isqrt(p)+1)):
        raise ValueError("Expected a prime between 2 and 3037000499")
    source = np.asarray(matrix, dtype=object)
    if source.ndim != 2:
        raise ValueError("Expected a rectangular matrix")
    a = np.fromiter((index(x) % p for x in source.flat), np.int64, source.size).reshape(source.shape)
    k = 0
    for j in range(a.shape[1]):
        rows = np.flatnonzero(a[k:, j])
        if not len(rows):
            continue
        i = k + rows[0]
        a[[i, k]] = a[[k, i]]
        a[k] = a[k] * pow(int(a[k, j]), -1, p) % p
        below = a[k+1:]
        below[:] = (below - below[:, j, None] * a[k]) % p
        k += 1
        if k == len(a):
            break
    return k
