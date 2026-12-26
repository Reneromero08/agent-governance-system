"""Build a common orbit alphabet from the geometry of future predictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from functools import cache
from itertools import combinations

import numpy as np

from learner_repair import Q, demand
from validate_law import gram, group, words

BUDGETS = (256, 2048)
TIMES = (0, 8, 16, 32, 64, 128, 256)
TOTAL = sorted({n+m for n in BUDGETS for m in TIMES} | set(TIMES))


def cycle(g):
    # Fix a temporary origin and direction. Adjacent signs are chosen to
    # turn every link negative, with one arbitrary reference sign.
    size = len(g)
    off = np.abs(g.copy())
    np.fill_diagonal(off, 0)
    peak = off.max()
    neighbors = [np.flatnonzero(row == peak).tolist() for row in off]
    demand(peak > 0 and all(len(q) == 2 for q in neighbors), "Need two neighbors")
    sites, signs = [0], [1]
    for _ in range(size-1):
        prev = sites[-1]
        rest = sorted(set(neighbors[prev])-set(sites))
        demand(bool(rest), "Disconnected cycles")
        sites.append(rest[0])
        signs.append(-int(np.sign(g[prev, rest[0]]))*signs[-1])
    u = np.zeros_like(g)
    u[sites, range(size)] = signs
    h = u.T @ g @ u
    demand(h[0, -1] == -peak and np.all(h == h.T), "Inconsistent signs")
    demand(all(np.array_equal(row, np.roll(h[0], i)) for i, row in enumerate(h)),
           "Not a homogeneous circle")
    return u


def orbit(w):
    out = set()
    for p in (w, w[::-1]):
        for i in range(len(w)):
            a = p[i:]+p[:i]
            out.add(a)
            out.add(tuple(-x for x in a))
    return out


@cache
def alphabet():
    unseen = set()
    for zero in range(11):
        for pos in combinations([i for i in range(11) if i != zero], 5):
            unseen.add(tuple(0 if i == zero else 1 if i in pos else -1 for i in range(11)))
    codes = []
    while unseen:
        chunk = orbit(min(unseen))
        demand(chunk <= unseen, "Broken partition")
        codes.append(sorted(chunk))
        unseen -= chunk
    demand(len(codes) <= 128, "Packet overflow")
    values = np.array([w for chunk in codes for w in chunk], dtype=np.int64)
    ids = np.repeat(np.arange(len(codes)), list(map(len, codes)))
    return values, ids


def evidence(model, raw, checkpoints):
    u = cycle(gram(model))
    dictionary, _ = alphabet()
    basis = dictionary @ u.T
    pooled = group(model)
    x = np.array([[v/r[0] for v in r[1:]] for r in pooled.a])
    per_word = np.log1p(x @ basis.astype(float).T)
    indices = pooled.ids[words(raw)]
    demand(max(checkpoints) <= len(indices), "Short evidence path")
    result = {n: np.bincount(indices[:n], minlength=len(x)).astype(float) @ per_word
              for n in checkpoints}
    demand(all(np.isfinite(y).all() for y in result.values()), "Impossible word")
    return u, result


def packet(logs):
    _, ids = alphabet()
    masses = np.bincount(ids, weights=np.exp(logs-logs.max()))
    return int(np.argmax(masses))


def posterior(logs, u, code=None, skeptical=False):
    values, ids = alphabet()
    if code is None:
        index, adjustment = slice(None), 0
    else:
        subset = ids == code
        demand(subset.any(), "Unknown packet")
        index = slice(None) if skeptical else subset
        # A uniform base prior plus an equally weighted uniform orbit prior.
        adjustment = np.log1p(len(ids)/subset.sum())*subset if skeptical else 0
    a = logs[index]+adjustment
    weights = np.exp(a-a.max())
    estimate = u @ (weights @ values[index] / weights.sum())
    return np.rint(Q*np.clip(estimate, -1, 1)).astype(np.int64).tolist()


def predictions(u, logs, received, stale):
    records = []
    for i, n in enumerate(BUDGETS):
        for m in TIMES:
            row = logs[m]
            estimates = dict(local=posterior(row, u), total=posterior(logs[n+m], u))
            for label, code in (("source", received[i]), ("stale", stale[i])):
                estimates[label] = posterior(row, u, code)
                estimates[label+"_mix"] = posterior(row, u, code, True)
            records.append(dict(n=n, m=m, weights=estimates))
    return records
