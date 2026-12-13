"""Exact likelihood coordinates for the pre-purchase cube. Run from the Lab root."""
import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb, gcd
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

if __package__:
    from .draw_ten import EDGES, WORLDS, HORIZON
else:
    from draw_ten import EDGES, WORLDS, HORIZON


def require(condition, message):
    if not condition:
        raise ValueError(message)


REFERENCE = Path(__file__).with_name("memory_reference.json")
MEMBERS = np.array([[v in w for v in range(8)] for w in WORLDS], dtype=np.int32)
TOUCH = np.array([[v in e for v in range(8)] for e in EDGES], dtype=np.int32)
ARITY = MEMBERS @ TOUCH.T
SIX = TOUCH[:, [0, 3, 5, 1, 2, 4]]
PLACES = HORIZON ** np.arange(6, dtype=np.int32)
SIX_CODES = SIX @ PLACES
MASKS = [m for k in range(13) for m in combinations(range(12), k)]


def check_reference():
    """Check the frozen inputs without importing or requiring an untracked experiment."""
    record = json.loads(REFERENCE.read_text())
    checked = []
    for name, digest in record["sha256"].items():
        path = REFERENCE.parents[1] / name
        if not path.exists() and name.endswith("/phase_transfer/book.json"):
            continue
        require(path.resolve() == path, "Unexpected link")
        content = path.read_bytes()
        require(sha256(content).hexdigest() == digest, "Reference changed: " + name)
        src = json.loads(content)
        if path.stem == "frequency":
            require(record["settled"] == src["totals"]["frequency"]["all"]
                    and record["policy_by_time"] == src["policy_by_time"], "Policy reference")
        elif path.stem == "counters":
            require(record["six"] == [b for a, b in src["sizes"]], "Counter reference")
        else:
            require(record["posterior"] == src["classes"], "Class reference")
        checked.append(path.name)
    return checked


def walsh(x):
    """Unnormalized integer version of the EIGEN_HOLO butterfly."""
    data = x.copy()
    for width in (1, 2, 4):
        view = data.reshape(-1, 2, width)
        a, b = view[:, 0].copy(), view[:, 1].copy()
        view[:, 0], view[:, 1] = a + b, a - b
    return data


def frame(perm, shift):
    vertices = [shift ^ sum(((v >> j) & 1) << i for i, j in enumerate(perm)) for v in range(8)]

    def images(items):
        return tuple(items.index(tuple(sorted(vertices[v] for v in item))) for item in items)

    return images(WORLDS), images(EDGES)


FRAMES = [frame(p, b) for b in range(8) for p in permutations(range(3))]
AXES = FRAMES[:6]


def image(s, mapping):
    return tuple(sorted(mapping[i] for i in s))


@cache
def support(m):
    return tuple(np.flatnonzero(ARITY[:, m].all(axis=1)).tolist())


GROUPS = defaultdict(list)
for mask in MASKS:
    GROUPS[support(mask)].append(mask)


@cache
def cuts(t, k):
    """Positive counts on exactly k observed edges, in lexicographic order."""
    if k == 0:
        require(t == 0, "Only the initial record can be empty")
        return np.empty((1, 0), dtype=np.int32)
    points = np.array([(0, *v, t) for v in combinations(range(1, t), k - 1)], dtype=np.int32)
    return np.diff(points, axis=1)


def independent(rows):
    """Return the independent rows and pivot columns, using exact integer operations."""
    pivots = {}
    chosen = []
    for i, v in enumerate(rows.tolist()):
        for j, q in pivots.items():
            if v[j]:
                v = [a*q[j] - b*v[j] for a, b in zip(v, q)]
                g = gcd(*v)
                if g:
                    v = [a//g for a in v]
        if any(v):
            j = next(k for k, a in enumerate(v) if a)
            pivots[j] = v
            chosen.append(i)
    return chosen, list(pivots)


class Basis:
    """Count only directions carried by edges still compatible with this support."""

    def __init__(self, s):
        self.valid = np.flatnonzero(ARITY[list(s)].all(axis=0))
        self.rows = np.vstack([np.ones(12, dtype=np.int32), ARITY[list(s)] - 1])
        indices, cols = independent(self.rows[:, self.valid])
        self.selected = tuple(s[i-1] for i in indices[1:])
        self.features = self.rows[indices]
        self.codes = PLACES[:len(self.selected)] @ (ARITY[list(self.selected)] - 1)
        # The inverse only proposes integers. Acceptance checks the full identity exactly.
        minor = self.features[:, self.valid[cols]].astype(np.int64)
        self.scale = round(np.linalg.det(minor))
        require(self.scale != 0, "Dependent basis")
        adj = np.rint(self.scale * np.linalg.inv(minor)).astype(np.int64)
        self.decode = self.rows[:, self.valid[cols]] @ adj
        require(np.array_equal(self.decode @ self.features[:, self.valid],
                               self.scale * self.rows[:, self.valid]), "Lossy basis")

    def powers(self, keys, t):
        if not t:
            require(len(keys) == 1 and keys[0] == 0, "Bad initial key")
            return np.zeros((1, len(self.rows)-1), dtype=np.int32)
        digits = keys[:, None] // PLACES[:len(self.selected)] % HORIZON
        counts = np.column_stack((np.full(len(keys), t, np.int32), digits))
        numerators = counts @ self.decode[1:].T
        result = numerators // self.scale
        require(np.array_equal(result * self.scale, numerators)
                and result.min() >= 0 and result.max() <= t, "Bad exponent")
        return result.astype(np.int32)


basis = cache(Basis)


def verify():
    h = walsh(TOUCH)
    require((h[:, 0] == 2).all() and (h[:, 7] == 0).all(), "Parity or clock")
    require(np.array_equal(walsh(MEMBERS)[:, 1:7] @ h[:, 1:7].T,
                           8 * (ARITY-1)), "Wrong Walsh projection")
    ranks, moves, translations = Counter(), 0, 0
    for s in GROUPS:
        b = basis(s)
        ranks[len(b.selected)] += 1
        require(set(b.valid) == set().union(*GROUPS[s]), "Incompatible history")
        require(all(WORLDS.index(w) in s for w in ((0, 3, 5, 6), (1, 2, 4, 7))), "Lost parity")
        for e in range(12):
            child = tuple(i for i in s if ARITY[i, e])
            dest = basis(child)
            require(e in dest.valid and set(b.valid) <= set(dest.valid), "Invalid update")
            indices = [0] + [s.index(w)+1 for w in dest.selected]
            before = b.decode[indices] @ b.features[:, b.valid]
            require(np.array_equal(before, b.scale * dest.features[:, b.valid])
                    and np.array_equal(b.rows[indices, e], dest.features[:, e]), "Wrong update")
            moves += 1
        for worlds, edges in FRAMES:
            dest = basis(image(s, worlds))
            back = {worlds[w]: i+1 for i, w in enumerate(s)}
            indices = [0] + [back[w] for w in dest.selected] if len(dest.valid) else []
            perm = [edges[i] for i in b.valid]
            require(sorted(perm) == dest.valid.tolist()
                    and np.array_equal(b.decode[indices] @ b.features[:, b.valid],
                                       b.scale * dest.features[:, perm]), "Bad frame transfer")
            translations += 1
    return dict(ranks=dict(sorted(ranks.items())), updates=moves, transfers=translations)


def keys_at(masks, t, codes):
    arrays = [cuts(t, len(m)) @ codes[list(m)] for m in masks if 0 < len(m) <= t or not (m or t)]
    if not arrays:
        return np.empty(0, np.int32)
    return np.unique(arrays[0] if len(arrays) == 1 else np.concatenate(arrays))


def census(project):
    sizes = [0]*HORIZON
    for s, masks in GROUPS.items():
        codes = basis(s).codes if project else SIX_CODES
        for t in range(len(masks[0]), HORIZON):
            sizes[t] += len(keys_at(masks, t, codes))
    return sizes


def benchmark(rounds):
    require(rounds > 0, "Positive round count required")
    reference = json.loads(REFERENCE.read_text())
    raw = [comb(t+11, 11) for t in range(HORIZON)]
    require(sum(raw) == 141120525, "Wrong histogram count")
    for t in range(HORIZON):
        for k in range(1, min(12, t)+1):
            cuts(t, k)
    start = perf_counter()
    for s in GROUPS:
        basis(s)
    setup = perf_counter()-start
    records = {}
    for i in range(rounds):
        for method in (("six", "posterior") if i % 2 == 0 else ("posterior", "six")):
            start = perf_counter()
            sizes = census(method == "posterior")
            seconds = perf_counter()-start
            require(sizes == reference[method], "Census mismatch for " + method)
            record = records.setdefault(method, dict(seconds=[], states=sum(sizes),
                                                     index_bytes=4*sum(sizes), peak_bits=(max(sizes)-1).bit_length()))
            record["seconds"].append(round(seconds, 4))
            record["median_seconds"] = round(median(record["seconds"]), 4)
    return dict(raw=sum(raw), basis_setup_seconds=round(setup, 4), methods=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, help="Also benchmark both exact index builds")
    args = parser.parse_args()
    print("Checked inputs", check_reference(), flush=True)
    if args.rounds is not None:
        print(json.dumps(benchmark(args.rounds), indent=2), flush=True)
    print(json.dumps(verify(), indent=2))
