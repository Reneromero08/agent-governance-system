"""Retain all compatible instruments and let the fitted model choose each joint reading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from functools import lru_cache
from random import Random
from math import log

from bridge import check, ident
from compose import combine

FEATURES = ("weight", "length", "trailing", "mod7", "runs")
ALL = tuple(range(384))


@lru_cache(None)
def feature(key, b):
    return dict(weight=b.bit_count(), length=b.bit_length(),
                trailing=(b & -b).bit_length()-1 if b else 6,
                mod7=b % 7, runs=(b & ~(b << 1)).bit_count())[key]


@lru_cache(None)
def columns(xor, cue):
    # Apply the actual inherited combination table to generate hypotheses.
    v = cue
    table = []
    for _ in range(6):
        table.extend(combine(xor, v, b, 6) for b in range(64))
        v = 2*v%64+v//32
    return tuple(table)


def encode_mass(logits):
    # Quantization makes exact comparisons stable after a native round trip.
    from math import exp
    return [max(1, round(10000*exp(x))) for x in logits]


def factor(key, factors):
    return [factors[h//64]*factors[6+feature(key, h%64)] for h in ALL]


def estimate(key, records):
    first = [1]*6
    size = [sum(feature(key, b) == j for b in range(64)) for j in range(7)]
    second = [1]*7
    for h in records:
        first[h//64] += 1
        second[feature(key, h%64)] += 1
    # Per-program density, corrected for unequal cell sizes.
    logits = [log(c/sum(first)) for c in first]
    logits += [log(c/max(s, 1)) for c, s in zip(second, size)]
    return logits


def controls(records):
    return dict(original=[1]*384, shortest=[1 << (6-(h%64).bit_count()) for h in ALL],
                empirical=[1+records.count(h) for h in ALL])


def ask(cues, xor, weights, buy, allowance=20, shuffle=None):
    check(len(cues) == 2 and all(type(x) is int and x in range(64) for x in cues)
          and (cues[0]^cues[1]).bit_count() == 1, "Unauthorized context")
    check(len(weights) == 384 and all(type(w) is int and w > 0 for w in weights), "Bad prior")
    tables = [columns(xor, c) for c in cues]
    remaining = list(ALL)
    path, observed, work = [], set(), 0
    rng = Random(shuffle) if shuffle is not None else None
    for _ in range(allowance):
        if not remaining or len(observed) == 2:
            break
        votes = [0]*128
        for slot, table in enumerate(tables):
            if slot in observed:
                continue
            work += len(remaining)
            for h in remaining:
                votes[64*slot+table[h]] += weights[h]
        pos = (votes.index(max(votes)) if rng is None else
               rng.choice([j for j, v in enumerate(votes) if v]))
        slot, word = divmod(pos, 64)
        predicted = votes[pos]
        total = sum(weights[h] for h in remaining)
        charge = buy(slot, word)
        check(type(charge) is int and charge in (-128, 0, 128), "Unsupported reading")
        if charge:
            observed.add(slot)
        remaining = [h for h in remaining if (tables[slot][h] == word) == bool(charge)]
        path.append([slot, word, predicted, total, charge, len(remaining)])
    answer = remaining[0] if len(remaining) == 1 and len(observed) == 2 else None
    return dict(rule=answer, trace=path, work=work, unresolved=remaining)


def grade(sessions):
    return [sum(r["rule"] is not None for r in sessions), -sum(len(r["trace"]) for r in sessions)]


def recover(xor, record, cue):
    check(record["rule"] is not None and record["unresolved"] == [record["rule"]] and
          type(cue) is int and 0 <= cue < 64, "Underdetermined program")
    return columns(xor, cue)[record["rule"]]
