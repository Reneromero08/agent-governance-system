"""Backward minimization of unspent handoffs, retaining support for certification."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.observability import conflict

if __package__:
    from .draw_ten import WITH, WORLDS, certified, events
    from .memory_basis import (ARITY, AXES, FRAMES, GROUPS, HORIZON, MASKS, PLACES,
                               REFERENCE, basis, cuts, image, keys_at, require, support)
else:
    from draw_ten import WITH, WORLDS, certified, events
    from memory_basis import (ARITY, AXES, FRAMES, GROUPS, HORIZON, MASKS, PLACES,
                              REFERENCE, basis, cuts, image, keys_at, require, support)


BITS = 1 << np.arange(12, dtype=np.uint16)
EARLY = ((1, 0, 0, 0, 2), (1, 1, 0, 0, 2))
LATE = ((11, 11, 10, 6, 5, 4, 3, 2, 0, 0), (11, 10, 6, 5, 4, 3, 2, 0, 0, 0))


@cache
def canonical(s):
    """Normalize a whole support once so all its histories share the same coordinate map."""
    return min((image(s, w), w, e) for w, e in AXES)


@cache
def restrict(s, e):
    return tuple(w for w in s if ARITY[w, e])


def offers(horizon):
    """Exact continuation counts when buying now, keeping the true box fixed."""
    cells = [(s, w) for s in GROUPS for w in s]
    first = {s: j for j, (s, w) in enumerate(cells) if w == s[0]}
    loc = {cell: i for i, cell in enumerate(cells)}
    masks = {s: sum(1 << w for w in s) for s in GROUPS}
    edge = np.array([[e for x, e in events(WORLDS[w])] for s, w in cells])
    target = np.array([[loc[restrict(s, e), w] for e in row] for (s, w), row in zip(cells, edge)])
    # The revealed endpoint and all later edge intersections commute.
    opened = np.array([[certified(masks[s] & WITH[x]) for x in WORLDS[w]] for s, w in cells],
                      dtype=np.int64)
    for t in reversed(range(horizon)):
        if 70 * 2**t * 12**(horizon-t) > np.iinfo(np.int64).max:
            opened = opened.astype(object)
        gain = np.zeros(edge.shape, dtype=opened.dtype)
        np.add.at(gain, (np.arange(len(cells))[:, None], edge), opened[target, np.arange(12)//3])
        yield t, {s: gain[j:j+len(s)] for s, j in first.items()}
        if t:
            opened = sum(opened[i] for i in target.T)


def classes(matrix):
    """Exact row comparison, including the order of the offers. No hash clustering."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or not matrix.shape[1] or matrix.dtype.kind not in "iu":
        raise ValueError("Expected integer decision rows with at least one column")
    if matrix.dtype != np.uint32 and matrix.size and (
            int(matrix.min()) < 0 or int(matrix.max()) > np.iinfo(np.uint32).max):
        raise ValueError("Decision labels must fit uint32")
    rows = np.ascontiguousarray(matrix, dtype="<u4")
    packed = rows.view(np.dtype((np.void, 4*rows.shape[1]))).ravel()
    unique, index = np.unique(packed, return_inverse=True)
    return len(unique), index.astype(np.uint32).ravel()+1


@dataclass
class Page:
    keys: np.ndarray
    actions: np.ndarray
    value: np.ndarray
    labels: np.ndarray

    def locate(self, codes):
        ids = np.searchsorted(self.keys, codes)
        require((ids < len(self.keys)).all() and np.array_equal(self.keys[ids], codes),
                "Unknown posterior in transfer")
        return ids


def project(s, exponents, target, mapping, edge=None):
    """Select the receiving basis using the old frame, then add the new edge once."""
    selected = basis(target).selected
    local = [mapping.index(i) for i in selected]
    updates = exponents[:, [s.index(j) for j in local]]
    if edge is not None:
        updates = updates + (ARITY[local, edge]-1)
    return updates @ PLACES[:len(local)]


def fixed_page(s, t, gain, future):
    keys = keys_at(GROUPS[s], t, basis(s).codes)
    powers = basis(s).powers(keys, t)
    buy = (np.int64(1) << powers.astype(np.int64)) @ gain
    word = np.zeros((len(keys), 12), dtype=np.uint32)
    if future:
        for e in range(12):
            target, mapping, _ = canonical(restrict(s, e))
            child = future[target]
            idx = child.locate(project(s, powers, target, mapping, e))
            wait = child.value[idx]
            # Zero denotes purchase. A wait must specify the entire continuation.
            word[:, e] = np.where(buy[:, e] >= wait, 0, child.labels[idx])
            np.maximum(buy[:, e], wait, out=buy[:, e])
    actions = (word == 0) @ BITS
    count, labels = classes(word)
    page = Page(keys, actions, buy.sum(axis=1), labels)
    return page, count, len(np.unique(actions))


def corner_labels(s, pages, t):
    """Target arrives after the message. Keep a fixed-task class for each possible target."""
    powers = basis(s).powers(pages[s].keys, t)
    matrix = np.empty((len(powers), 8), dtype=np.uint32)
    for corner, (shift, _) in enumerate(FRAMES[::6]):
        target, mapping, _ = canonical(image(s, shift))
        composed = tuple(mapping[i] for i in shift)
        dest = pages[target]
        idx = dest.locate(project(s, powers, target, composed))
        matrix[:, corner] = dest.labels[idx]
    return matrix


def representatives():
    return [m for m in MASKS if m == min(image(m, e) for _, e in AXES)]


def policy_hash(t, pages, reps):
    """Expand the compressed answer to the frequency study's frozen row order."""
    digest = sha256()
    for m in reps:
        if len(m) > t or (t > 0 and not m):
            continue
        target, _, perm = canonical(support(m))
        codes = cuts(t, len(m)) @ basis(target).codes[[perm[e] for e in m]]
        page = pages[target]
        rules = page.actions[page.locate(codes)]
        restored = np.zeros(len(rules), dtype=np.uint16)
        for e, dest in enumerate(perm):
            restored |= ((rules >> dest) & 1) << e
        digest.update(restored.astype("<u2").tobytes())
    return digest.hexdigest()


def lookup(pages, history, corner=0):
    """Return a history's class, probability address and buy mask in the caller's frame."""
    shift = FRAMES[6*corner][1]
    observed = tuple(shift[e] for e in history)
    s = support(tuple(sorted(set(observed))))
    target, _, perm = canonical(s)
    page = pages[target]
    code = sum(int(basis(target).codes[perm[e]]) for e in observed)
    j = page.locate(np.array([code]))[0]
    actions = int(page.actions[j])
    mask = sum(((actions >> perm[shift[e]]) & 1) << e for e in range(12))
    return s, int(page.labels[j]), code, mask


def check_examples(t, pages):
    """Both pairs are reachable by waiting, including the late pair at every corner."""
    if t <= 4:
        pair = [lookup(pages, h[:t]) for h in EARLY]
        if t < 4:
            require(all((p[3] >> h[t]) & 1 == 0 for p, h in zip(pair, EARLY)), "Early purchase")
        if t == 3:
            a, b = pair
            require(a[0] == b[0] and a[3] == b[3] and a[1] != b[1], "No split after waiting")
        if t == 4:
            require([(p[3] >> 2) & 1 for p in pair] == [0, 1], "Future choices should differ")
    if t <= 10:
        for corner in range(8):
            a, b = (lookup(pages, h[:t], corner) for h in LATE)
            if t < 10:
                require(all((p[3] >> h[t]) & 1 == 0 for p, h in zip((a, b), LATE)), "Late prefix")
            else:
                require(a[2] != b[2] and a[3] == b[3], "Bad late merge")
                require(conflict((a[:2], b[:2]), next_edge_probabilities()) == (0, 1),
                        "Missing forecast witness")


@cache
def next_edge_probabilities():
    """Exact probability of edge zero for the two decision-equivalent histories."""
    result = []
    for history in LATE:
        weights = ARITY[:, history].prod(axis=1, dtype=np.int64)
        result.append(Fraction(int(weights @ ARITY[:, 0]), 12*int(weights.sum())))
    require(result == [Fraction(5, 36), Fraction(3, 20)], "Forecast witness")
    return tuple(result)


def solve(horizon=HORIZON, verbose=False):
    require(1 <= horizon <= HORIZON, "Unsupported horizon")
    reference = json.loads(REFERENCE.read_text())
    fixed = Counter(canonical(s)[0] for s in GROUPS)
    any_corner = Counter(min(image(s, w) for w, e in FRAMES) for s in GROUPS)
    require(any_corner.keys() <= fixed.keys(), "Missing orientation")
    reps = representatives()
    future = {}
    records = []
    for t, gain in offers(horizon):
        pages = {}
        raw = posterior = single = now = multi = 0
        for s, weight in fixed.items():
            if len(GROUPS[s][0]) > t or (not GROUPS[s][0] and t):
                continue
            page, count, distinct = fixed_page(s, t, gain[s], future)
            pages[s] = page
            raw += weight * sum(comb(t-1, len(m)-1) if m else 1 for m in GROUPS[s])
            posterior += weight * len(page.keys)
            single += weight * count
            now += weight * distinct
        for s, weight in any_corner.items():
            if s in pages:
                sig = corner_labels(s, pages, t)
                multi += weight * classes(sig)[0]
        require(raw == comb(t+11, 11) and posterior == reference["posterior"][t], "Layer size")
        require(now <= single <= multi <= posterior, "Wrong partition refinement")
        if horizon == HORIZON:
            require(policy_hash(t, pages, reps) == reference["policy_by_time"][t],
                    f"Policy mismatch at t={t}")
            check_examples(t, pages)
        records.append(dict(t=t, next_action=now, fixed=single, late=multi, posterior=posterior))
        if verbose:
            print(records[-1], flush=True)
        future = pages
    score = int(future[support(())].value[0])
    if horizon == HORIZON:
        require(score == reference["settled"], "Initial value changed")
    return dict(settled=score, layers=records[::-1])


if __name__ == "__main__":
    result = solve(verbose=True)
    print("Settled", result["settled"])
    for name in ("next_action", "fixed", "late", "posterior"):
        counts = [row[name] for row in result["layers"]]
        print(name, sum(counts), max(counts), (max(counts)-1).bit_length())
