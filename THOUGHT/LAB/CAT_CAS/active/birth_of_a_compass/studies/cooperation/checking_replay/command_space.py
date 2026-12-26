"""Enumerate the affine images, menu classes, sufficient observations and witness.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from collections import Counter
from itertools import product

from wiring import (HOME, check, encode, library, seal, source_hashes, transform_losses,
                    transforms)
from policy_dp import FIRST, TYPES, exact
from readers import assay


def orbit(mask):
    counts = Counter(transform_losses(mask, g, b) for g in transforms() for b in range(8))
    check(len(set(counts.values())) == 1, "Nonuniform image")
    return frozenset(counts)


def geometry():
    images = [orbit(m) for m in (0, 36, 102)]
    check([len(x) for x in images] == [1, 28, 14], "Different failure classes")
    menus = {s: orbit(s) for s in FIRST}
    check(menus[15].isdisjoint(menus[23]) and len(menus[15] | menus[23]) == 70, "Menu classes")
    masks, groups = library()
    for m in set(v for row in masks.values() for v in row):
        check(m.bit_count() in (0, 2, 4) and images[m.bit_count()//2] == orbit(m), "Bad orbit")
    catalog = []
    for x, options in enumerate(groups):
        counts = Counter(tuple(i.bit_count()//2 for i in masks[b]) for b in options)
        catalog += [(x, list(k), c) for k, c in counts.items()]
        check({k: 5*v for k, v in counts.items()} ==
              {k: w*len(options) for y, k, w in TYPES if x == y}, "Different latent type prior")
    for s, variants in menus.items():
        for menu, orbit_masks in product(variants, images):
            t = images.index(orbit_masks)
            freq = Counter(m & menu for m in orbit_masks)
            for hits in range(5):
                counts = {freq[k] for k in range(256) if k & menu == k and k.bit_count() == hits}
                check(len(counts) == 1, "Exact locations contain extra evidence")
                total = sum(v for k, v in freq.items() if k.bit_count() == hits)
                check(total*28 == FIRST[s][hits][t]*len(orbit_masks), "Wrong first observation law")
    widths = []
    for size in range(9):
        candidates = [p for p in range(256) if p.bit_count() == size]
        hidden = [sum(m & p == 0 for m in images[1]) for p in candidates]
        check(set(hidden) == {(8-size)*(7-size)//2}, "Wrong number of hidden pairs")
        if size <= 6:
            for p in candidates:
                check({m & p for m in images[1]} ==
                      {k for k in range(256) if k & p == k and k.bit_count() <= 2}, "Pair simulation")
        else:
            check(all(p & m for p in candidates for m in images[1] | images[2]), "Seven missed")
        widths.append(dict(size=size, menus=len(candidates), hidden_pairs=hidden[0]))
    return dict(realizations=catalog, orbits=list(map(len, images)), menus={s:len(v) for s,v in menus.items()},
                first=FIRST, widths=widths)


def twins():
    masks, groups = library()
    group = transforms()
    chart = group[144]
    check(group[0] == tuple(range(8)) and transform_losses(36, chart, 0) == 48, "Chart mismatch")
    records = []
    for last, label in ((27, 1), (23, 0)):
        mids = [53, 29, 60, last]
        profiles = [next(i for i, opts in enumerate(groups) if b in opts) for b in mids]
        check(len(set(profiles)) == 4 and int({1, 2, 4} <= set(profiles)) == label, "Wrong witness")
        board = [masks[b].copy() for b in mids]
        if label == 0:
            board[-1][-1] = transform_losses(board[-1][-1], chart, 0)
        local = assay((board, board), "local")
        answer, price, warnings, tape = local
        log = list(zip(*[iter(bytes.fromhex(tape))]*4))
        check((answer, price, warnings) == (1, 64, 0) and log[-1] == (3, 2, 15, 0), "Wrong local trace")
        records.append(dict(middle=mids, profiles=profiles, truth=label, losses=board, paid=log,
                            follow_up=board[-1][-1] & 240))
    check(records[0]["paid"] == records[1]["paid"] and
          [r["follow_up"] for r in records] == [0, 48], "Unpaired transcripts")
    return dict(records=records, last_chart_if_negative=chart)


def report(write=False):
    record = dict(hashes=source_hashes(HOME, ["command_space.py", "draws.json"]), geometry=geometry(),
                  witness=twins(), costs=exact())
    seal("geometry.json", encode(record), write)
    print("Menu orbits, witness and exact costs", record["costs"]["uncapped"])
