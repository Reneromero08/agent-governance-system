"""Exact grouping of integer rows (base mass, signed response coefficients)."""
from math import gcd
from operator import index

import numpy as np


def classes(keys):
    """Dense first-occurrence labels. Do not narrow an index before counting."""
    unique = {}
    ids = np.fromiter((unique.setdefault(tuple(key), len(unique)) for key in keys),
                      dtype=np.intp)
    return ids.astype(np.uint16) if len(unique) <= 65536 else ids


def _integers(rows):
    a = np.asarray(rows, dtype=object)
    if a.ndim != 2:
        raise ValueError("Expected an integer matrix")
    # Even an object array can contain fixed-width NumPy scalars.
    return np.fromiter(map(index, a.flat), dtype=object, count=a.size).reshape(a.shape)


def proportional(rows):
    """Group equal response/base ratios using primitive integer rows."""
    def primitive(row):
        values = tuple(map(index, row))
        if len(values) < 2 or values[0] <= 0:
            raise ValueError("Each likelihood row needs positive mass and coefficients")
        divisor = gcd(*values)
        return tuple(x // divisor for x in values)

    return classes(primitive(row) for row in rows)


def pool(rows, ids):
    """Sum dense groups using Python integers, including totals above int64."""
    a = _integers(rows)
    return _sum_groups(a, ids)


def _sum_groups(a, ids):
    ids = np.asarray(ids)
    if (not len(a) or ids.shape != (len(a),) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= len(a)):
        raise ValueError("Expected one bounded, nonnegative integer group per row")
    size = int(ids.max()) + 1
    if len(np.unique(ids)) != size:
        raise ValueError("Group labels must be dense from zero")
    result = np.zeros((size, a.shape[1]), dtype=object)
    np.add.at(result, ids, a)
    return result


def exact_pool(rows):
    """Return the word-to-group map and summed rows, checking every ratio."""
    a = _integers(rows)
    ids = proportional(a)
    summed = _sum_groups(a, ids)
    if not np.array_equal(a[:, 1:] * summed[ids, :1], summed[ids, 1:] * a[:, :1]):
        raise ArithmeticError("Changed likelihood ratio")
    return ids, summed
