"""Learn a temporal partition and carry all minimum-degree Boolean completions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B invent.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass

import numpy as np


ALPHABET = 256
WORDS = range(ALPHABET)
FULL = (1 << ALPHABET) - 1
PURCHASES, REPEATS = 8, 256
# Polynomial coefficients are packed by subset. Bit 0 is the constant.
# The same transform maps coefficients to a truth table and back.
MONOMIAL = tuple(sum(1 << x for x in WORDS if (x & m) == m) for m in WORDS)


def indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length()-1
        bits ^= bit


def transform(poly):
    table = 0
    for i in indices(poly):
        table ^= MONOMIAL[i]
    return table


def pack(values):
    return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")


def bits(table):
    return np.unpackbits(np.frombuffer(table.to_bytes(32, "little"), dtype=np.uint8), bitorder="little")


def temporal_cut(pairs):
    """Extract a single binary reading from unlabeled, ordered nearby packets."""
    ids = pairs.astype(np.int64)
    counts = np.bincount(256*ids[:, 0]+ids[:, 1], minlength=256**2).reshape(256, 256)
    counts += counts.T.copy()
    active = counts.sum(axis=0) > 0
    if active.sum() < 2:
        raise ValueError("Need at least two distinct observations")
    matrix = counts[np.ix_(active, active)].astype(np.float64)
    matrix -= matrix.mean(axis=0, keepdims=True)
    matrix -= matrix.mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(matrix)
    labels = vectors[:, -1] < 0
    y = np.zeros(ALPHABET, dtype=np.uint8)
    y[active] = labels ^ labels[0]
    return pack(active), pack(y)


def agreement(table, pairs):
    readings = bits(table)[pairs]
    return int(np.count_nonzero(readings[:, 0] == readings[:, 1]))


def mask_of(xs):
    return pack(np.bincount(np.asarray(xs).ravel(), minlength=ALPHABET) != 0)


@dataclass(frozen=True)
class Family:
    degree: int
    rank: int
    base: int
    directions: tuple

    def unknown(self):
        out = 0
        for direction in self.directions:
            out |= transform(direction)
        return out

    def query(self):
        return next(indices(self.unknown()), None)

    def responses(self, x):
        return sum(((transform(direction) >> x) & 1) << j
                   for j, direction in enumerate(self.directions))

    def constrain(self, x, value):
        """Intersect the affine solution space with one additional equation."""
        eq = self.responses(x)
        if not eq:
            raise ValueError("No split at this packet")
        i = next(indices(eq))
        pivot = self.directions[i]
        residual = ((transform(self.base) >> x) & 1) ^ value
        new = tuple(v ^ pivot if eq & (1 << j) else v
                    for j, v in enumerate(self.directions) if i != j)
        return Family(self.degree, self.rank+1, self.base ^ (pivot if residual else 0), new)


def reduce_column(basis, column, coefficients):
    while column:
        pivot = column.bit_length()-1
        if pivot not in basis:
            break
        values, poly = basis[pivot]
        column ^= values
        coefficients ^= poly
    return column, coefficients


def complete(support, reading, max_degree=8):
    """Add all products of one degree before deciding whether a fit exists."""
    basis, kernel = {}, []
    for degree in range(max_degree+1):
        for index, column in enumerate(MONOMIAL):
            if index.bit_count() != degree:
                continue
            values, coeff = reduce_column(basis, column & support, 1 << index)
            if values:
                basis[values.bit_length()-1] = values, coeff
            else:
                kernel.append(coeff)
        rest, poly = reduce_column(basis, reading & support, 0)
        if not rest:
            return Family(degree, len(basis), poly, tuple(kernel))
    return None


def rank(columns):
    basis = {}
    for column in columns:
        out, _ = reduce_column(basis, column, 0)
        if out:
            basis[out.bit_length()-1] = out, 0
    return len(basis)


@dataclass(frozen=True)
class Fit:
    support: int
    labels: int
    hits: int
    family: Family | None


def fit(pairs, check):
    support, labels = temporal_cut(pairs)
    hits = agreement(labels, check)
    if mask_of(check) & ~support or hits < 320:
        return Fit(support, labels, hits, None)
    return Fit(support, labels, hits, complete(support, labels))


def resolve(fit_result, neighbors):
    """Each reply is a vector of familiar packet IDs, never a target label."""
    family = fit_result.family
    queries = []
    if family is None or len(family.directions) > PURCHASES:
        return None, queries
    read = bits(fit_result.labels)
    while family.directions:
        x = family.query()
        if x is None or (fit_result.support >> x) & 1:
            raise ValueError("Expected a new, disputed packet")
        ids = neighbors(x)
        if len(ids) != REPEATS or mask_of(ids) & ~fit_result.support:
            raise ValueError("Unexpected comparison")
        ones = int(read[ids].sum())
        r = max(ones, REPEATS-ones)
        queries.append((x, ones))
        if 7**r * 3**(REPEATS-r) < 4096 * 5**REPEATS:
            return None, queries
        family = family.constrain(x, int(2*ones > REPEATS))
    return family.base, queries
