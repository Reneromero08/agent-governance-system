"""Prime-field rank for integer measurement tables, including exact counts."""
from math import isqrt
from operator import index


def gf2_rank_bits(rows):
    """Rank over GF(2) of nonnegative integer masks, one per row.

    Bit j represents column j. Consume the iterable once and retain one
    pivot per independent row. Masks may be wider than a machine word.
    """
    pivots = {}
    for row in rows:
        mask = index(row)
        if mask < 0:
            raise ValueError("Packed rows must be nonnegative integers")
        while mask:
            bit = mask.bit_length() - 1
            pivot = pivots.get(bit)
            if pivot is None:
                pivots[bit] = mask
                break
            mask ^= pivot
    return len(pivots)


def gf2_rank_indices(width, rows):
    """Rank of sparse rows given by column indices. Repetitions cancel in pairs."""
    n = index(width)
    if n < 0:
        raise ValueError("Expected a nonnegative column count")

    def masks():
        for row in rows:
            mask = 0
            for column in row:
                j = index(column)
                if not 0 <= j < n:
                    raise ValueError(f"Column {j} outside a matrix of width {n}")
                mask ^= 1 << j
            yield mask

    return gf2_rank_bits(masks())


def rank_mod(matrix, prime=1_000_003):
    """Return rank over F_p, a lower bound on rational rank.

    Reduce arbitrary-size integers before narrowing, as in Lost Origin.
    Bound the modulus so vectorized elimination cannot overflow int64.
    """
    import numpy as np

    p = index(prime)
    if not 2 <= p <= isqrt(2**63 - 1) or any(p % d == 0 for d in range(2, isqrt(p)+1)):
        raise ValueError("Expected a prime between 2 and 3037000499")
    # Existing integer arrays can be packed without boxing every coefficient.
    native = p == 2 and isinstance(matrix, np.ndarray) and matrix.dtype.kind in "biu"
    source = np.asarray(matrix) if native else np.asarray(matrix, dtype=object)
    if source.ndim != 2:
        raise ValueError("Expected a rectangular matrix")
    if p == 2:
        if native:
            bits = source & 1
        else:
            bits = np.fromiter((index(x) & 1 for x in source.flat), np.uint8, source.size)
        packed = np.packbits(bits.reshape(source.shape), axis=1, bitorder="little")
        return gf2_rank_bits(int.from_bytes(row, "little") for row in packed)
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
