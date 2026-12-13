"""Independent truth tables for the signed sensor, single-frame law and calibrated releases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from collections import Counter
from functools import lru_cache
from random import Random

from bridge import check, digest, ident
from deck import deck


def cover():
    # Bit j of each integer is one of 256 possible pairs. This does
    # not use the two-arm pulse code or the hypothesis search.
    ones = {}
    for z in range(64):
        mask = int("1"+format(z//8, "03b")+"1"+format(z%8, "03b"), 2)
        ones[z] = sum(1 << j for j in range(256) if (j & mask).bit_count() % 2)
    verified = 0
    for word in range(64):
        for sign in range(2):
            vec = ones[word] if sign else ((1 << 256)-1)^ones[word]
            frames = [(j%16, j//16) for j in range(256) if vec >> j & 1]
            check(len(frames) == 128 and sorted(frames) == sorted(deck(word, sign)), "Wrong deck")
            for side in (0, 1):
                freq = Counter(p[side] for p in frames)
                check(freq == {j: 8 for j in range(16)}, "Visible in one frame")
            for m in range(64):
                observed = 128-2*(ones[m] & vec).bit_count()
                check(observed == ((1-2*sign)*128 if word == m else 0), "Spurious joint signal")
                verified += 1
    check(len(set(deck(None, 0))) == 256 and all(bits.bit_count() == 128 for bits in ones.values()),
          "Incorrect flat control")
    return dict(paired=verified, flat=64, correct_marginals=256)


@lru_cache(None)
def rotate(cue, axis):
    return sum(1 << ((i+axis)%6) for i in range(6) if (cue >> i) & 1)


@lru_cache(None)
def matches(cue, query):
    return tuple(axis*64+(query ^ rotate(cue, axis)) for axis in range(6))


def invoice(world, index, slot, query):
    count = 256 if world["absent"] else 128
    truth = world["axis"]*64+world["shift"]
    seen = truth in matches(world["cues"][slot], query)
    signal = 0 if world["absent"] or not seen else 128*(-1)**world["signs"][slot]
    rng = Random(world["seed"]*512+slot*64+query)
    stamp = digest(bytes(rng.getrandbits(1) for _ in range(count)))
    return [index, slot, query, signal, count, stamp, stamp]


def trace(world, index, item, cap, records):
    # Keep a truth set directly. Every possible result corresponds to
    # one translation for each of the six rotations.
    support = set(range(384))
    actual = 64*world["axis"]+world["shift"]
    hits, used, work = set(), set(), 0
    check(1 <= len(item["path"]) <= cap, "Wrong spend")
    for action in item["path"]:
        slot, query = divmod(action, 64)
        check(slot in (0, 1) and slot not in hits and action not in used, "Illegal pulse")
        used.add(action)
        work += (2-len(hits))*len(support)
        bill = invoice(world, index, slot, query)
        records.append(bill)
        possible = set(matches(world["cues"][slot], query))
        check(possible & support, "Experiment cannot match any hypothesis")
        if bill[3]:
            support &= possible
            hits.add(slot)
        else:
            support -= possible
    if not world["absent"]:
        check(actual in support, "Lost the truth")
    rule = actual if len(hits) == 2 and len(support) == 1 else None
    check(ident(sorted(support)) == item["remaining"] and item["rule"] == rule
          and item["work"] == work, "Invalid release or incorrect work")
    check(rule is not None or not support or len(item["path"]) == cap, "Premature stop")
    return rule


def accounting(actual, receipts):
    expected = {label: dict(purchases=len(data), shots=sum(v[4] for v in data),
                            digest=ident(data)) for label, data in receipts.items() if data}
    check(expected == actual, "Mismatch in measured replies, accounting or tape")
    return {key: sum(v[key] for v in actual.values()) for key in ("purchases", "shots")}


def follow(world, idx, rule, answers, receipts):
    if rule is None:
        check(answers is None, "Follow-up without proof")
        return False
    check(len(answers) == 2, "Incomplete transfer")
    correct = True
    for slot, (q, orientation) in enumerate(answers, start=2):
        check(rule in matches(world["cues"][slot], q), "Substituted instrument")
        bill = invoice(world, idx, slot, q)
        receipts.append(bill)
        check(orientation == (int(bill[3] < 0) if bill[3] else None), "Misreported sign")
        correct &= orientation == world["signs"][slot]
    return correct
