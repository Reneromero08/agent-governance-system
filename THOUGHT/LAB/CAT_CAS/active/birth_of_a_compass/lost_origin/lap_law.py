"""Integrate the lap likelihood over hidden masks, both parities and all readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from math import comb, isqrt, log

import numpy as np

from origin_source import HOME, PINS, BUDGET, check, seal, source_hashes
from link_source import canonical
from four_bits import WORDS

REP = sorted(set(canonical(h)[0] for h in range(2048)))
INDEX = np.array([REP.index(canonical(h)[0]) for h in range(2048)])
WEIGHT = np.array([h.bit_count() for h in REP])
SIZE = np.bincount(INDEX)
TRUE = np.flatnonzero(WEIGHT <= 8)
PRIME = 1000003
SCALE = 1 << 96
LABELS = ("shape", "matched", "count", "single")


def rate(r, t, high):
    p = 30 if high else 2
    return sum(comb(r, j)*p**j*(67-p)**(r-j) for j in range(t, r+1))


@cache
def polynomial():
    # Group raw outcomes by true class, emitted class and overlap.
    terms = Counter((i, int(j), (REP[i] & y).bit_count())
                    for i in TRUE.tolist() for y, j in enumerate(INDEX))
    table = sorted({(int(WEIGHT[i]), int(WEIGHT[j]), k) for i, j, k in terms})
    ids = {p: j for j, p in enumerate(table)}
    entries = [(i*len(REP)+j, ids[WEIGHT[i], WEIGHT[j], k], n)
               for (i, j, k), n in terms.items()]
    return table, np.array(entries).T


def emission(r, t, exact):
    den = 67**r
    low, high = rate(r, t, False), rate(r, t, True)
    check(0 < low < high < den, "Invertible site channel")
    if not exact:
        low, high, den = low/den, high/den, 1.0
    basis, (cells, ids, n) = polynomial()
    values = [high**k*(den-high)**(a-k)*low**(b-k)*(den-low)**(11-a-b+k)
              for a, b, k in basis]
    if exact:
        out = np.zeros(len(REP)**2, dtype=object)
        np.add.at(out, cells, np.array(values, dtype=object)[ids]*n.astype(object))
    else:
        out = np.bincount(cells, np.array(values)[ids]*n, minlength=len(REP)**2)
    e = out.reshape(len(REP), len(REP))[TRUE]
    if exact:
        check(np.all(e > 0) and np.all(e.sum(axis=1) == den**11), "Bad emission")
    return e, den**11


def grouped(matrix):
    # Summing over the shapes of both observed masks leaves two counts.
    labels = np.eye(12, dtype=matrix.dtype)[WEIGHT]
    return labels.T @ matrix @ labels


@cache
def joint(r, t, exact=True):
    e, span = emission(r, t, exact)
    a, z = WEIGHT[TRUE], SIZE[TRUE]
    w = z*np.array([comb(11, 8-int(i)) for i in a])
    check(w.sum() == WORDS, "Hidden word weights")
    total = w @ e
    by_size = np.eye(9, dtype=e.dtype)[a].T @ (z[:, None]*e)
    aligned = e.T @ (w[:, None]*e)
    other = by_size.T @ by_size[::-1]
    shared = WORDS*(aligned+other)
    free = 2*np.outer(total, total)
    den = 2*(WORDS*span)**2
    if exact:
        for m in (shared, free):
            check(np.all(m == m.T) and m.sum() == den and np.all(m > 0), "Bad joint law")
        check(np.all(shared.sum(axis=0) == free.sum(axis=0)), "Changed marginal")
    return shared, free, den


def laws(r, t, shape, exact=True):
    a, b, den = joint(r, t, exact)
    return (a, b, den) if shape else (grouped(a), grouped(b), den)


def rank(matrix, p=PRIME):
    # Lower bound on rational rank. Rows are kept reduced before products.
    a = np.array(matrix % p, dtype=np.int64)
    k = 0
    for j in range(a.shape[1]):
        rows = np.flatnonzero(a[k:, j])
        if rows.size:
            i = k+rows[0]
            a[[i, k]] = a[[k, i]]
            a[k] = (a[k]*pow(int(a[k, j]), -1, p)) % p
            a[k+1:] = (a[k+1:]-a[k+1:, j, None]*a[k]) % p
            k += 1
    return k


def grid():
    for r in range(1, 13):
        for t in range(1, r+1):
            scores = {}
            for name in ("shape", "count"):
                a, b, den = laws(r, t, name == "shape", False)
                affinity = float(np.sqrt(a*b).sum())/den
                scores[name] = round(-log(affinity)/(22*r), 12)
            yield dict(r=r, t=t, **scores)


def table_hash(a):
    h = sha256()
    for x in a.flat:
        h.update((str(x)+"\n").encode("ascii"))
    return h.hexdigest()


def bounds(config):
    r, t, shape = config
    a, b, den = laws(r, t, shape)
    n = BUDGET//r
    roots = sum(isqrt((x*y) << 192) for x, y in zip(a.flat, b.flat))
    lower = roots//den
    upper = (roots+a.size+den-1)//den
    check(0 < lower <= upper < SCALE, "Affinity enclosure")
    # An exact fixed-n equal-prior bound is (upper / SCALE)^n / 2.
    tv = abs(a-b).sum()/(2*den)
    return dict(r=r, t=t, shape=shape, cap=n, cells=a.size, shared=table_hash(a),
                independent=table_hash(b), rank=rank(a-b), tv=round(tv, 14),
                affinity=[lower, upper, SCALE], map_bound=float(f"{upper**n/(2*SCALE**n):.12g}"),
                rate=round(-log(upper/SCALE)/(22*r), 12))


def run(write=False):
    search = list(grid())
    a, b = (max(search, key=lambda row: row[name]) for name in ("shape", "count"))
    settings = [(a["r"], a["t"], True), (a["r"], a["t"], False),
                (b["r"], b["t"], False), (1, 1, True)]
    records = {k: bounds(c) for k, c in zip(LABELS, settings)}
    for rec in records.values():
        row = next(g for g in search if (g["r"], g["t"]) == (rec["r"], rec["t"]))
        check(rec["rate"] == row["shape" if rec["shape"] else "count"], "Selection drift")
    record = dict(hashes=source_hashes(HOME, [*PINS, "origin_source.py", "four_bits.py",
                                             "minimum.json", "lap_law.py"]),
                  detected=records, grid=search, prime=PRIME, classes=len(REP), latent=len(TRUE))
    seal("design.json", record, write)
    return record
