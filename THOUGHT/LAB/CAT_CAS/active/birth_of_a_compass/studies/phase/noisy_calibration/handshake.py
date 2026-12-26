"""Register the sender from samples and construct receiver votes from the phase word.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
from fractions import Fraction
from functools import cache
from random import Random

import numpy as np

from family_maps import (ARITY, BOXES, CORNERS, EDGES, HOME, MATCH, N, OLD, SEED, basis,
                         borrow, check, packed, read, seal, source_hashes, universe)
from book import atlas
from incidence import charts, from_reveals, inverse, push_edges
from relay import experiments, reframe, send, vocabulary

# The two MEM-02 prefixes use the printed A, B, C bit order, low bit first.
MEM = ((7, 7, 10, 5, 6, 8, 9, 0, 2, 2), (7, 10, 5, 6, 8, 9, 0, 2, 2, 2))


def cases():
    for h, e in experiments()+[(h, 2) for h in MEM]:
        yield h, e, 0
    r = Random(SEED)
    for n in range(240):
        w = r.choice(BOXES)
        seq = []
        for _ in range((4, 10, 16, 18)[n % 4]+1):
            x = r.choice(w)
            y = x ^ r.choice((1, 2, 4))
            seq.append(EDGES.index(tuple(sorted((x, y)))))
        yield tuple(seq[:-1]), seq[-1], r.randrange(N)


def sensor(r):
    # Sample uniformly over 24 local pairs. This is the marginal law
    # after redrawing a box for each draw. Use the known size to stop.
    v, e = r.sample(range(8), 8), r.sample(range(12), 12)
    stream, seen = [], set()
    while len(seen) != 24:
        i = r.randrange(12)
        pair = e[i], v[r.choice(EDGES[i])]
        stream.append(pair)
        seen.add(pair)
    return stream, e


def calibrate(stream, anchors):
    counts = np.zeros((12, 8), dtype=np.int32)
    for u, v in stream:
        counts[u, v] += 1
    if np.count_nonzero(counts) < 24:
        return None
    edges = from_reveals(counts)
    fits = []
    for chart in charts(edges):
        mapped = push_edges(edges, chart)
        if tuple(EDGES.index(mapped[u]) for u in anchors) == MATCH:
            fits.append(mapped)
    check(len(fits) == 1, "Sender registration")
    return tuple(EDGES.index(pair) for pair in fits[0])


def speak(words, incidence_stream, anchors, local, drift):
    # Input contains neither B's task nor the future observation.
    order = calibrate(incidence_stream, anchors)
    if order is None:
        return None
    # After registration the local readings have canonical edge names.
    # coordinates(EDGES, 0) is the identity.
    return send(words, tuple(EDGES), tuple(order[x] for x in local), drift)


@cache
def recenter(c):
    p = tuple(x ^ c for x in range(8))
    return p, tuple(EDGES.index(pair) for pair in push_edges(EDGES, p))


def decode(db, t, packet):
    state = db.open(t, packet)
    menus = []
    for c in CORNERS:
        p, edges = recenter(c)
        m = db.choices(t, reframe(state, p))
        menus.append(sum(((m >> u) & 1) << e for e, u in enumerate(edges)))
    weights = np.array([0 if z < 0 else 1 << z for z in state], dtype=np.int64)
    return state, menus, (weights @ ARITY).tolist(), (weights @ (ARITY**2)).tolist(), int(weights.sum())


def votes(menus, offer):
    table, corners = universe()
    bits = np.asarray(menus, dtype=np.int32)[corners]
    return packed((bits >> table[:, offer]) & 1)


@cache
def images(offer):
    table, _ = universe()
    return tuple(packed(table[:, offer] == j) for j in range(12))


def forecast_masks(row):
    # Group the possible physical edges by their exact forecast numerators.
    # Both denominators are common to all dictionaries.
    masks = images(row["offer"])
    groups = {}
    for j, key in enumerate(zip(row["once"], row["twice"])):
        groups[key] = groups.get(key, 0) | masks[j]
    return tuple(groups.values())


def evaluate(prefix, offer, corner, state, menus):
    # Reference uses the uncompressed prefix and the full backward value table.
    check(state == basis.exact(prefix), "Different phase interpretation")
    s = basis.solve()
    for c in CORNERS:
        edges = recenter(c)[1]
        h = tuple(edges[e] for e in prefix)
        for e in range(12):
            check(basis.decision(s, h, edges[e]) == bool(menus[c] >> e & 1), "Atlas disagreement")
    edges = recenter(corner)[1]
    price = basis.prices(tuple(edges[e] for e in prefix), edges[offer])
    return price["take"]-price["wait"]


def run(write=False):
    db = atlas()
    check(db.digests == read(OLD/"book.json")["table_digests"], "Changed policy")
    words = vocabulary(db)
    table, corners = universe()
    out = []
    for n, (h, edge, truth) in enumerate(cases()):
        r = Random(SEED*1000+n)
        events, names = sensor(r)
        key = tuple(names[i] for i in MATCH)
        a, loan = borrow(np.asarray(events, dtype=np.uint8), SEED*1000+300+n)
        local = tuple(names[e] for e in h)
        check(calibrate(a[:-1], key) is None, "Early release")
        packet = speak(words, a, key, local, tuple(r.randrange(8) for _ in h))
        state, menus, once, twice, total = decode(db, len(h), packet)
        check(sum(once) == 12*total and min(once) > 0, "Impossible offer or different law")
        offer = inverse(table[truth].tolist())[edge]
        c = int(corners[truth])
        margin = evaluate(h, edge, c, state, menus)
        check(bool(votes(menus, offer) >> truth & 1) == (margin >= 0), "Vote disagreement")
        out.append(dict(prefix=h, draws=len(events), receipt=loan, packet=packet.hex(), truth=truth,
                        offer=offer, corner=c, edge=edge, margin=margin, menus=menus, once=once,
                        twice=twice, mass=total))
    check(len(out) == 250 and out[8]["menus"] == out[9]["menus"], "MEM-02 action")
    check([Fraction(x["once"][2], 12*x["mass"]) for x in out[8:10]]
          == [Fraction(5, 36), Fraction(3, 20)], "MEM-02 forecast")
    rec = dict(hashes=source_hashes(HOME, ["certificates.json", "handshake.py"]),
               seed=SEED, cases=out, diagnostic=10, fresh=240, menu_checks=len(out)*60)
    seal("packets.json", rec, write)
    print("Registered", len(out), "messages", flush=True)
    return rec
