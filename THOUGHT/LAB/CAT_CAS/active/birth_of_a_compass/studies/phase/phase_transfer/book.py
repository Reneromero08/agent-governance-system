"""Compile the full-history policy on exact posterior classes and number messages by time.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from math import comb
import numpy as np

from basis import (ARITY, BOXES, HOME, HORIZON, MASKS, canonical, check, family,
                   seal, solve, source_hashes, splits)
from counters import undo

PLAN = {"CODEBOOK.md": "8fd453ea5e8efba72fbcbcaff01f03196a4a50f80fe3650a46473aa9d9303f41"}
# Two incidence counts can be eliminated using the public clock.
SIDES = ((0, 3, 5, 6), (1, 2, 4, 7))
COEFF = [[int(v in w)-int(side[3] in w) for side in SIDES for v in side[:3]] for w in BOXES]
OFFSET = [sum(side[3] in w for side in SIDES)-1 for w in BOXES]


@cache
def frame(s):
    # Exact fraction-free elimination. A reduced row y is factor
    # times the candidate minus the current combination of basis rows.
    chosen, reducers, rows = [], [], []
    for w in range(70):
        if not (s >> w & 1):
            continue
        y, factor, coeff = COEFF[w], 1, [0]*6
        for col, base, linear in reducers:
            a, b = base[col], y[col]
            if b:
                factor *= a
                y = [a*i-b*j for i, j in zip(y, base)]
                coeff = [a*i+b*j for i, j in zip(coeff, linear)]
        if any(y):
            col = next(j for j in range(6) if y[j])
            linear = [-x for x in coeff]
            linear[len(chosen)] = factor
            reducers.append((col, y, linear))
            coeff, factor = [0]*6, 1
            coeff[len(chosen)] = 1
            chosen.append(w)
        rows.append((w, coeff, factor))
    # The affine reconstruction is verified directly on all 12
    # possible input columns, hence on every sum of these columns.
    terms = []
    for w, coeff, factor in rows:
        b = factor*OFFSET[w]-sum(v*OFFSET[i] for v, i in zip(coeff, chosen))
        terms.append((w, coeff[:len(chosen)], b, factor))
    lhs = (ARITY[[w for w, _, _, _ in terms]].astype(np.int64)-1)
    lhs *= np.array([d for _, _, _, d in terms])[:, None]
    rhs = np.array([c for _, c, _, _ in terms], dtype=np.int64) @ (ARITY[chosen]-1)
    rhs += np.array([b for _, _, b, _ in terms])[:, None]
    check(np.array_equal(lhs, rhs), "Bad affine basis")
    return tuple(chosen), terms


def digits(s, key, t):
    rows, terms = frame(s)
    selected = [(key//(20**i))%20 for i in range(len(rows))]
    out = [-1]*70
    for w, coeff, bias, factor in terms:
        z, remainder = divmod(sum(x*y for x, y in zip(coeff, selected))+bias*t, factor)
        check(remainder == 0 and 0 <= z <= t, "Invalid code")
        out[w] = z
    return tuple(out)


def pack(s, posterior):
    return sum(posterior[w]*20**i for i, w in enumerate(frame(s)[0]))


@cache
def lift(m):
    c, p = canonical(m)
    edges = [p.index(i) for i in c]
    ids = frame(family(m))[0]
    # Each observed edge contributes zero or one tick per selected
    # box. No base-20 digit can carry before the twentieth draw.
    ticks = np.array([sum((int(ARITY[w, e])-1)*20**i for i, w in enumerate(ids))
                      for e in edges], dtype=np.int64)
    return c, p, ticks


def column(m, t, flags):
    c, p, ticks = lift(m)
    codes = splits(t, len(m)) @ ticks
    return (codes << 12) | undo(p)[flags[c]]


class Atlas:
    def __init__(self):
        check(source_hashes(HOME, PLAN) == PLAN, "Changed extension")
        # Compile in canonical coordinates, independently of either
        # observer's token assignment. No transfer case enters the fit.
        policy = solve()["flags"]
        self.pages, self.starts, self.sizes = [], [], []
        self.volume = self.raw = 0
        self.digests = []
        for t in range(HORIZON):
            groups = defaultdict(list)
            for m in MASKS:
                if 0 < len(m) <= t or not (t or m):
                    groups[family(m)].append(m)
            pages, starts, n, raw = {}, [], 0, 0
            h = sha256()
            for s, masks in sorted(groups.items()):
                entries = np.concatenate([column(m, t, policy[t]) for m in masks])
                raw += len(entries)
                items = np.unique(entries)
                codes = (items >> 12).astype(np.uint32)
                actions = (items & 4095).astype(np.uint16)
                check((codes[1:] > codes[:-1]).all(), "Conflicting actions in one posterior")
                pages[s] = (n, codes, actions)
                starts.append((n, s))
                self.volume += codes.nbytes+actions.nbytes
                h.update(s.to_bytes(9, "little")+len(codes).to_bytes(4, "little"))
                h.update(codes.astype("<u4").tobytes()+actions.astype("<u2").tobytes())
                n += len(codes)
            check(raw == comb(11+t, 11), "Incomplete layer")
            self.raw += raw
            self.pages.append(pages)
            self.starts.append(starts)
            self.sizes.append(n)
            self.digests.append(h.hexdigest())
            if t in (4, 10, 15, 17, 18, 19):
                print("Posterior classes", t, n, "from", raw, flush=True)

    def locate(self, t, state):
        check(len(state) == 70 and 0 <= t < HORIZON, "Invalid clock or length")
        s = sum(1 << w for w, z in enumerate(state) if z >= 0)
        check(s in self.pages[t], "Unreachable support")
        start, codes, actions = self.pages[t][s]
        key = pack(s, state)
        i = int(codes.searchsorted(key))
        check(i < len(codes) and int(codes[i]) == key and digits(s, key, t) == state, "Unknown state")
        return start+i, int(actions[i])

    def width(self, t):
        return ((self.sizes[t]-1).bit_length()+7)//8

    def send(self, t, state):
        return self.locate(t, state)[0].to_bytes(self.width(t), "little")

    def open(self, t, packet):
        check(0 <= t < HORIZON and len(packet) == self.width(t), "Wrong message length")
        address = int.from_bytes(packet, "little")
        check(address < self.sizes[t], "Unknown address")
        i = bisect_right(self.starts[t], (address, 1 << 70))-1
        start, s = self.starts[t][i]
        key = int(self.pages[t][s][1][address-start])
        return digits(s, key, t)

    def choices(self, t, state):
        return self.locate(t, state)[1]


@cache
def atlas():
    return Atlas()


def run(write=False):
    db = atlas()
    ranks = Counter(len(frame(s)[0]) for s in {family(m) for m in MASKS})
    check(db.raw == 141120525 and sum(ranks.values()) == 3518, "Coverage")
    rec = dict(hashes=source_hashes(HOME, [*PLAN, "loop.json", "book.py"]),
               histogram_count=db.raw, ranks=dict(ranks), classes=db.sizes,
               bits=[(n-1).bit_length() for n in db.sizes], payload_bytes=db.volume,
               table_digests=db.digests)
    seal("book.json", rec, write)
    print("Bits", rec["bits"], "bytes of array data", db.volume, flush=True)
    return rec
