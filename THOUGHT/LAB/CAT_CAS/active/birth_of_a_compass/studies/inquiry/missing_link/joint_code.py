"""Encode optimal quotes before the access conditions are announced.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations

from link_source import (FEES, HOME, UNIT, canonical, check, read, rows, seal, source_hashes)
from shape_certificate import describe
import shape_certificate

LOCK = {
    "boundary.json": "670f389934d4770b4d99f09d838d7fe316a09f0d8ef665aa7dab24424d6b671e",
    "../hidden_order/shapes.json": "f283e94cc67fd76f64e8e0b36b8b39f9cad293a23b3b8f2ea83fdc4864490a34",
    "trees.jsonl": "a34b5ff2becacd18034fb1c2f411bd7540f01b14dd800331e0b6351e6ad126fb",
}


def quotes():
    prior = read("../hidden_order/shapes.json")
    check(prior["twice_returns"] == [22, 29, 35], "Return menu")
    known = {tuple(p["key"]): tuple(map(Fraction, p["exact"])) for p in prior["profiles"]}
    new = {}
    for rec in rows("trees.jsonl"):
        menu = [(p["fee"], p["cap"]) for p in rec["policies"]]
        check(menu == [(fee, cap) for fee in FEES for cap in (2, 3)], "Fee menu")
        new[rec["h"]] = tuple(Fraction(p["net"], rec["weight"]*UNIT) for p in rec["policies"])
    for h in range(2048):
        yield known[describe(h)[0]]+new[canonical(h)[0]]


def compress(values, indices):
    table = {}
    labels = []
    for row in values:
        key = tuple(row[i] for i in indices)
        labels.append(table.setdefault(key, len(table)))
    return labels


def count(values, indices):
    return len(set(compress(values, indices)))


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Quote inputs")
    shape_certificate.run()
    data = list(quotes())
    menu = tuple(range(15))
    labels = compress(data, menu)
    joint = compress(data, (0, 1, 2, 4))
    new = compress(data, menu[3:])
    known = compress(data, menu[:3])
    check(labels == joint and new == compress(data, (4,)), "Separating quotes")
    sizes = [len(set(v)) for v in (known, new, joint)]
    check(sizes == [26, 19, 36], "Messages")
    codes = []
    freq = Counter(joint)
    for label in range(sizes[2]):
        h = joint.index(label)
        row = data[h]
        codes.append(dict(message=label, first=h, count=freq[label], hidden=new[h],
                          exact=list(map(str, row)),
                          witness=[int(row[i]*10**9) for i in (0, 1, 2, 4)]))
    for h, label in enumerate(joint):
        check(tuple(map(Fraction, codes[label]["exact"])) == data[h], "Decoder")
    unique = set(data)
    best = [max(count(unique, js) for js in combinations(menu, k)) for k in range(1, 5)]
    check(best == [19, 31, 34, 36], "Separating subset size")
    check(len({tuple(c["witness"]) for c in codes}) == 36 and
          len({c["witness"][-1] for c in codes}) == 19, "Witness resolution")
    extend = [count(unique, (0, 1, 2, k)) for k in menu[3:]]
    out = dict(hashes=source_hashes(HOME, [*LOCK, "joint_code.py"]),
               histories=len(labels), messages=sizes, largest_by_width=best, extension=extend,
               codes=codes, encoder=joint)
    seal("messages.json", out, write)
    print("Messages for known, hidden and combined menus", sizes, flush=True)
    return out
