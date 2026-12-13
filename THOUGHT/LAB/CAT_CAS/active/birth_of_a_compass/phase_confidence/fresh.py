"""Generate an independent panel with visible, erased, shifted and bijectively renamed tags.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from random import Random

import numpy as np

from sensor import (BLOCK, HOME, LIMIT, N, OLD, basis, borrow, check, draw, observe, read, seal,
                    source_hashes, universe, votes)
from handshake import (BOXES, EDGES, MATCH, atlas, calibrate, decode, evaluate, inverse, sensor,
                       speak, vocabulary)

PLAN = {
    "RESERVE.md": "e8e0a9d37a200421e6729781960dcd6041b15e49e0ebe38e017fd893c4d05c38",
    "summary.json": "265c470bb2df9e699bfbb9cfe34531f67de5ac8e68e9321c19d943d024abdffb",
}
SEED = 792314
CHANNELS = ("clock", "erased", "shift", "recode", "unordered")


def generate():
    r = Random(SEED)
    for n in range(240):
        w = r.choice(BOXES)
        seq = []
        for _ in range((4, 10, 16, 18)[n % 4]+1):
            x = r.choice(w)
            y = x ^ r.choice((1, 2, 4))
            seq.append(EDGES.index(tuple(sorted((x, y)))))
        yield tuple(seq[:-1]), seq[-1], r.randrange(N)


def run(write=False):
    check(source_hashes(HOME, PLAN) == PLAN, "Follow-up inputs")
    db = atlas()
    check(db.digests == basis.read("book.json")["table_digests"], "Different codebook")
    words, (table, corners) = vocabulary(db), universe()
    rows = []
    for n, (h, e, truth) in enumerate(generate()):
        r = Random(SEED*1000+n)
        events, names = sensor(r)
        matched = tuple(names[i] for i in MATCH)
        samples, loan = borrow(np.asarray(events, dtype=np.uint8), SEED*1000+300+n)
        check(calibrate(samples[:-1], matched) is None, "Unpaid sensor registration")
        message = speak(words, samples, matched, tuple(names[i] for i in h),
                        tuple(r.randrange(8) for _ in h))
        state, menus, once, twice, mass = decode(db, len(h), message)
        c = int(corners[truth])
        offer = inverse(table[truth].tolist())[e]
        margin = evaluate(h, e, c, state, menus)
        check(bool(votes(menus, offer) >> truth & 1) == (margin >= 0), "Different action")
        rows.append(dict(prefix=h, edge=e, truth=truth, offer=offer, margin=margin, corner=c,
                         packet=message.hex(), menus=menus, once=once, twice=twice, mass=mass,
                         registration=len(events), loan=loan))
    data = dict(hashes=source_hashes(HOME, [*PLAN, "fresh.py"]), cases=rows, seed=SEED,
                codebook_bytes=db.volume, menu_checks=len(rows)*60)
    seal("fresh.json", data, write)
    print("Independent transfers", len(rows), flush=True)
    return data


def canonical(stream):
    # An online transformation. Encountering a previously unseen tag
    # assigns it the next number. No access to a future observation.
    names = {}
    return [(u, names.setdefault(z, len(names)), v) for u, z, v in stream]


def streams(i, row):
    r = Random(SEED*1000+600+i)
    d = universe()[0][row["truth"]].tolist()
    origin = r.randrange(11)
    split, displacement = r.choice((48, 64, 80)), r.randrange(1, 11)
    tape = []
    for t in range(LIMIT):
        u, z, erased, ticket = r.randrange(12), r.randrange(11), r.randrange(11), r.randrange(67)
        normal = draw(d, u, ticket, (z-origin) % 11 < 4)
        shifted = draw(d, u, ticket, (z-origin-(displacement if t >= split else 0)) % 11 < 4)
        tape.append([u, z, erased, normal, shifted])
    values, receipt = borrow(np.asarray(tape, dtype=np.uint8), SEED*1000+900+i)
    out = {arm: observe(values.tolist(), arm) for arm in CHANNELS[:3]}
    out["recode"] = [(u, 3*z % 11, v) for u, z, v in out["clock"]]
    out["unordered"] = canonical(out["clock"])
    check(out["unordered"] == canonical(out["recode"]), "Lost invariance")
    return out, dict(split=split, displacement=displacement, receipt=receipt)
