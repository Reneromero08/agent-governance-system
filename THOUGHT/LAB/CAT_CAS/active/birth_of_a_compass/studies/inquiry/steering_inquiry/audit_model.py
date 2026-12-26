"""Independently factor the predictive likelihood and reconstruct the anonymous sensors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from functools import reduce
from hashlib import sha256
from operator import or_
from random import Random

from bank import lines, read
from learner import ALL, ROWS, check
from audit_memory import column, labels, local


def columns(s, rows):
    names = labels(s, 1)
    out = {}
    for i in (*range(4, 64), *range(92, 96)):
        sites, flips = local(s, i, 1)
        cols = tuple(column(rows[i], physical, names) ^ (ALL*(flips >> j & 1))
                     for j, physical in enumerate(sites))
        packed = tuple(sum((c >> h & 1) << j for j, c in enumerate(cols)) for h in ROWS)
        out[i] = sites, flips, cols, packed
    return out


def measured(s, rows, tables, arm):
    paid, answers = [], []
    for i, (sites, flips, cols, patterns) in tables.items():
        r = rows[i]
        check(len(r["zero"]) == 64 and 0 <= min(r["zero"]) and max(r["zero"]) <= 112,
              "Indistinct sign")
        if i >= 16 and arm == "fair":
            signs = Random(5200000000+1000*s+i).getrandbits(16)
        else:
            signs = r["truth"][int(arm == "scrambled")]
        if i < 64:
            j = sites.index(r["q"] ^ 7)
            bit = (signs >> sites[j] ^ flips >> j) & 1
            paid.append(cols[j] ^ (ALL*bit))
        else:
            answers.append(tuple((signs >> k ^ flips >> j) & 1 for j, k in enumerate(sites)))
    return paid, answers


def start(warm):
    impossible = reduce(or_, warm, 0)
    anchors = [i for i in ROWS if not impossible >> i & 1]
    # Alternative factorization. Each reference has uniform direct,
    # uniform noisy and uniform random alternatives for each possible b.
    return (list(ROWS), len(anchors), 1, {a: [1]*96 for a in anchors})


def extend(state, patterns, bad, slope):
    possible, mass, coin, pairs = state
    alternatives = {}
    for a, prior in pairs.items():
        # Turn the reference into its opposite on a disagreement, so
        # closeness to this row always predicts the measured outcome.
        anchor = patterns[a] ^ (65535*(bad >> a & 1))
        alternatives[a] = [v*(32+slope*(8-(anchor ^ row).bit_count()))
                           for v, row in zip(prior, patterns, strict=True)]
    return [h for h in possible if not bad >> h & 1], mass*64, coin*32, alternatives


def evidence(state):
    possible, mass, coin, pairs = state
    return len(possible)*mass+coin*96*len(pairs)+sum(map(sum, pairs.values()))


def prediction(state, patterns, cols, slope):
    total = evidence(state)*64
    hit = [evidence(extend(state, patterns, ALL ^ col, slope)) for col in cols]
    return hit, total


def training_audit():
    data = read("fit.json")
    likelihoods = [1]*5
    records = lines("../anonymous_memory/records.jsonl")
    for entry in lines("training.jsonl"):
        rows = [next(records) for i in range(96)]
        s = rows[0]["s"]
        tables = columns(s, rows)
        bad, _ = measured(s, rows, tables, "scrambled")
        check(bad == entry["evidence"] and entry["boards"] == [list(tables[i][2]) for i in range(16, 64)],
              "Incorrect training projection")
        for slope in range(5):
            model = start(bad[:12])
            for i in range(16, 64):
                model = extend(model, tables[i][3], bad[i-4], slope)
            likelihoods[slope] *= evidence(model)
    check(next(records, None) is None, "Missing training stream")
    check([sha256(format(v, "x").encode()).hexdigest() for v in likelihoods] == data["likelihoods_sha256"]
          and likelihoods.index(max(likelihoods)) == data["agreements_quarters"], "Wrong likelihood fit")


def trial_models(paid, tables, slope):
    model = start(paid[:12])
    for i in range(12, 60):
        model = extend(model, tables[4+i][3], paid[i], slope)
        if i >= 27:
            yield i+1, model
