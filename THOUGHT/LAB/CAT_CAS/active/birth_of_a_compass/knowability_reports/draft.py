"""Grow executable search priorities using only visited frontiers and receipts.

FRAME: readout
OFF-FRAME: lossless byte retrieval by batched prefix verification
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_draft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn an experimental search program from its own rejected branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline byte-stream verification, no inference speed or hardware claim
"""
from collections import Counter
from heapq import heappush, heappop
from math import exp, log, log2

import numpy as np


def clip(x):
    return max(-192, min(192, x))


def initial(prob):
    if prob >= 1:
        return 192
    return clip(round(16*log(prob/(1-prob))))


PROB = [1/(1+exp(-i/16)) for i in range(-192, 193)]
DYNAMIC = [round(255*p) for p in PROB]
GRAD = np.array([round(4096*p) for p in PROB])
HESS = np.array([max(1, round(4096*p*(1-p))) for p in PROB])
LOOKUP = np.array(DYNAMIC, dtype=np.uint8)


def value(features, score, program):
    for root in program:
        tree = root
        while isinstance(tree, list):
            k, limit, lo, hi = tree
            x = features[k] if k < 16 else DYNAMIC[score+192]
            tree = lo if x <= limit else hi
        score = clip(score+tree)
    return score


def fit(examples, program):
    # Recompute the belief feature from the installed program even
    # when replaying a historical inventory collected by a different one.
    rows = np.frombuffer(b''.join(examples), dtype=np.uint8).reshape(-1, 20)
    x = rows[:, :17].copy()
    scores = rows[:, 17].astype(np.int32)+256*rows[:, 18].astype(np.int32)
    y = rows[:, 19].astype(np.int32)
    for tree in program:
        x[:, 16] = LOOKUP[scores]
        def apply(node, ids):
            if isinstance(node, int):
                scores[ids] = np.clip(scores[ids]+node, 0, 384)
            else:
                col, threshold, low, high = node
                mask = x[ids, col] <= threshold
                apply(low, ids[mask])
                apply(high, ids[~mask])
        apply(tree, np.arange(len(scores)))
    x[:, 16] = LOOKUP[scores]
    g, h = GRAD[scores]-4096*y, HESS[scores]

    def branch(ids, depth):
        gg, hh = g[ids], h[ids]
        G, H = float(gg.sum()), float(hh.sum())
        best = G*G/(H+8192)
        split = None
        if depth and len(ids) >= 128:
            for j in range(17):
                obs = x[ids, j]
                counts = np.bincount(obs, minlength=256).cumsum()
                ok = (counts >= 64) & (counts <= len(ids)-64)
                if not ok.any():
                    continue
                a = np.bincount(obs, weights=gg, minlength=256).cumsum()
                b = np.bincount(obs, weights=hh, minlength=256).cumsum()
                gains = a*a/(b+8192)+(G-a)**2/(H-b+8192)
                gains[~ok] = -1
                loc = int(np.argmax(gains))
                if gains[loc] > best:
                    best, split = gains[loc], (j, loc)
        if split is None:
            return max(-32, min(32, round(-12*G/(H+8192))))
        col, k = split
        mask = x[ids, col] <= k
        return [col, k, branch(ids[mask], depth-1), branch(ids[~mask], depth-1)]

    return branch(np.arange(len(scores)), 4)


class Past:
    def __init__(self, prefix, independent=False):
        self.raw = b''
        self.stats = {}
        self.independent = independent
        self.add(prefix)

    def add(self, data):
        self.cache = {}
        self.zero = None
        start = len(self.raw)
        self.raw += data
        if self.independent:
            self.stats = {b'': Counter(self.raw)}
            return
        for end in range(start, len(self.raw)):
            token = self.raw[end]
            for k in range(min(end, 12)+1):
                key = self.raw[end-k:end]
                if key not in self.stats:
                    self.stats[key] = {token: 1}
                else:
                    hist = self.stats[key]
                    hist[token] = hist.get(token, 0)+1

    def lookup(self, context):
        if self.independent and context not in self.stats:
            hist = {}
            pos = -1
            while True:
                pos = self.raw.find(context, pos+1, len(self.raw)-1)
                if pos < 0:
                    break
                byte = self.raw[pos+len(context)]
                hist[byte] = hist.get(byte, 0)+1
            self.stats[context] = hist
        return self.stats.get(context)

    def proposals(self, parent, mle):
        context = (self.raw[-12:]+parent)[-12:]
        rows = []
        for length in range(len(context)+1):
            hist = self.lookup(context[len(context)-length:])
            if not hist:
                break
            total, distinct = sum(hist.values()), len(hist)
            rows.append((length, hist, total, distinct))
        k, hist, total, _ = rows[-1]
        # Every shorter matching suffix is determined by the longest one.
        key = mle, context[len(context)-k:]
        if key in self.cache:
            return self.cache[key]
        if mle:
            top = sorted(hist, key=lambda v: (-hist[v], v))[:4]
        else:
            if self.zero is None:
                _, base, t, d = rows[0]
                self.zero = np.full(256, d/256)
                for x, count in base.items():
                    self.zero[x] += count
                self.zero /= t+d
            probs = self.zero.copy()
            for _, counts, t, d in rows[1:]:
                probs *= d
                for x, count in counts.items():
                    probs[x] += count
                probs /= t+d
            top = (-probs).argsort(kind='stable')[:4].tolist()
        answers = []
        for rank, byte in enumerate(top):
            s, hits, t, d = next((row for row in reversed(rows) if byte in row[1]),
                                 rows[0])
            answers.append((byte, (hist[byte]/total if mle else float(probs[byte])),
                            (rank, k, s, hits.get(byte, 0), t, d, k-s)))
        self.cache[key] = answers
        return answers

    def copying(self, size):
        lag = 1
        for n in range(12, 0, -1):
            previous = self.raw.rfind(self.raw[-n:], 0, len(self.raw)-1)
            if previous >= 0:
                lag = len(self.raw)-previous-n
                break
        block = self.raw[-lag:]
        proposal = (block*((size+lag-1)//lag))[:size]
        return [proposal[:i+1] for i in range(size)]


def propose(past, remain, mode, program, training=False):
    size = min(16, remain)
    if mode == 'copy':
        nodes = past.copying(size)
        return nodes, [], len(nodes)
    heap, offered, tree = [], [], []
    seen = 0

    def grow(parent, probability, maximum, minimum, total, worst):
        nonlocal seen
        if len(parent) == size:
            return
        for token, cond, evidence in past.proposals(parent, mode == 'mle'):
            path = parent+bytes([token])
            weight = probability*cond
            rank, _, support = evidence[:3]
            surprise = -8*log2(cond)
            stats = max(maximum, surprise), min(minimum, support), total+rank, max(worst, rank)
            if mode in ('wb', 'mle'):
                priority = weight
            else:
                data = (len(path), *evidence, round(surprise), round(-8*log2(weight)),
                        round(stats[0]), *stats[1:], token, parent[-1] if parent else past.raw[-1])
                features = bytes(min(255, x) for x in data)
                score = initial(weight)
                priority = value(features, score, program)
                if training:
                    offered.append((path, features+bytes([0])+(score+192).to_bytes(2, 'little')))
            seen += 1
            heappush(heap, (-priority, len(path), path, weight, stats))

    grow(b'', 1.0, 0, 12, 0, 0)
    while heap and len(tree) < 16:
        _, _, child, weight, stats = heappop(heap)
        tree.append(child)
        if len(tree) < 16:
            grow(child, weight, *stats)
    return tree, offered, seen
