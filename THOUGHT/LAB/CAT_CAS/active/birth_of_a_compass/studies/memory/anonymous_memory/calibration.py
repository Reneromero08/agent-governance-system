"""Give each reader an opaque codebook, passive examples and two shared purchases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from collections import Counter
import json
from random import Random

from observers import (ALL, RULES, WIDTH, colors, describe, distances, learn, register, translate)
from tapes import (HOME, check_file, blocks, digest, encode, journal, plan, public, purchase,
                   require, source_hashes)

FILTERS = {"3": 7, "5": 31, "7": 127, "9": 511, "sparse": 37}


def row_names(s, reader):
    return Random(4600000000+2*s+reader).sample(range(96), 96)


class View:
    def __init__(self, s, reader, row, words):
        draw = Random(4700000000+1000*s+2*row["i"]+reader)
        self.sites = draw.sample(range(16), 16)  # local -> physical
        self.flips = draw.getrandbits(16)
        self.table = [0]*16
        self.row = row
        for h, local in enumerate(row_names(s, reader)):
            for j, k in enumerate(self.sites):
                self.table[j] |= ((words[h] >> k ^ self.flips >> j) & 1) << local

    def buy(self, word, local):
        return purchase(self.row, word, self.sites[local]) ^ (self.flips >> local & 1)

    def mismatches(self, word, physical):
        j = self.sites.index(physical)
        return self.table[j] ^ (ALL if self.buy(word, j) else 0)


def visible_pool(history, kernel):
    bad = 0
    for i, failures in enumerate(reversed(history)):
        if kernel >> i & 1:
            bad |= failures
    return ALL ^ bad


def observations(s, rows):
    boards, readings, shared = [[], []], [[], []], []
    spec = plan(s)
    for i, row in enumerate(rows[:64]):
        words, site = public(row), row["q"]
        a, b = [View(s, side, row, words) for side in range(2)]
        if i < 4:
            boards[0].append(a.table)
            boards[1].append(b.table)
            if i < 2:
                hidden = words[spec["a"]]
                shared.append([a.mismatches(hidden, site), b.mismatches(hidden, site),
                               b.mismatches(hidden, site ^ 1), b.mismatches(words[spec["a"] ^ 2], site ^ 1)])
        else:
            hidden = row["truth"][1]
            readings[0].append(a.mismatches(hidden, site))
            readings[1].append(b.mismatches(hidden, site ^ 7))
    # Keep each anonymous response trace separate from the hidden menu.
    data = []
    for side in (0, 1):
        observed = readings[side]
        feedback = [[visible_pool(observed[i-WIDTH:i], kernel) for i in range(WIDTH, len(observed)+1)]
                    for kernel in FILTERS.values()]
        data.append(dict(purchases=observed, feedback=feedback))
    return dict(boards=boards, shared=shared, data=data)


def fit_observations(item):
    left, right = map(distances, item["boards"])
    c = Counter(colors(left, 0))
    unanchored = sorted(c.values())
    first, later = item["shared"]
    links = {}
    for name, i, j in (("honest", 1, 1), ("single", 2, 1), ("coherent", 3, 3)):
        mapping = register(left, right, first[0], first[i])
        verified = mapping is not None and translate(later[0], mapping) == later[j]
        links[name] = dict(mapping=mapping, accepted=verified)
    fits = [[describe(learn(trace["purchases"], y, side)) for y in trace["feedback"]]
            for side, trace in enumerate(item["data"])]
    return dict(unanchored=unanchored, links=links, fits=fits)


def decode(fit):
    if fit is None:
        return None
    return tuple(map(int, fit["table"])), tuple(fit["states"])


def fit_bank(write=False, paid=False):
    path = HOME/"calibration.jsonl"
    if paid:
        entries = list(map(json.loads, path.read_bytes().splitlines()))
    else:
        entries = [observations(s, rows) for s, rows in blocks()]
    require(len(entries) == 96, "Wrong calibration count")
    check_file(path.name, journal(entries), write)
    fits = [fit_observations(entry) for entry in entries]
    check_file("fits.jsonl", journal(fits), write)
    stats = {k: [sum(v["fits"][side][i] is not None for v in fits) for side in (0, 1)]
             for i, k in enumerate(FILTERS)}
    alignment = {k: dict(unique=sum(v["links"][k]["mapping"] is not None for v in fits),
                         accepted=sum(v["links"][k]["accepted"] for v in fits))
                 for k in ("honest", "single", "coherent")}
    sources = source_hashes(HOME, ["tape.json", "calibration.py", "observers.py", "calibration.jsonl", "fits.jsonl"])
    info = dict(hashes=sources, coverage=stats, alignment=alignment, purchase_count_per_pair=124,
                additional_fault_purchases_per_pair=4)
    check_file("fit.json", encode(info), write)
    print("Fit", digest("fit.json"), stats, alignment, flush=True)
    return fits
