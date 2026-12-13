"""Send a single feasibility answer from a reader who sees the next public board.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from collections import Counter
from itertools import product
from random import Random

from bank import HOME, check, digest, encode, journal, lines, read, seal, source_hashes
from two_futures import board, by_sets

PIN = "68938d7d648115d757f7362987fb0fbde20be5ed462288997eadc753d90959ed"


def groups(mask, col):
    return mask & ~col, mask & col


def hint(middle, partition):
    # Both four-row groups are known by prior agreement. The sender
    # knows neither the future answers nor the final public board.
    return int(all(any((part & col).bit_count() == 2 for col in middle) for part in partition))


def transact(mask, boards, message, answers):
    check(message in (0, 1), "Invalid one-bit channel")
    transcript = []
    for i, cols in enumerate(boards):
        if i == 0:
            j = 4 if message else 11
        else:
            j = min(range(16), key=lambda j: abs(mask.bit_count()-2*(mask & cols[j]).bit_count()))
        mask = groups(mask, cols[j])[answers[i]]
        transcript.append([j, answers[i], mask.bit_count()])
    return transcript


def scramble(cols, partition, seed):
    # Keep the paired groups in the scout's own chart. Matching
    # membership between the readers is setup, not part of the bit.
    rng = Random(seed)
    rows, sites = rng.sample(range(96), 96), rng.sample(range(16), 16)
    def translate(v):
        return sum(1 << j for i, j in enumerate(rows) if v >> i & 1)
    private = tuple(translate(cols[i]) ^ ((2**96-1)*rng.getrandbits(1)) for i in sites)
    return private, tuple(translate(p) for p in partition)


def verify(write=False):
    check(digest("proofs.json") == PIN, "Changed counterexample")
    witness = read("two_futures.json")
    mask = sum(1 << h for h in witness["chosen"])
    baseline, end = None, None
    options = {}
    for r in lines("fresh.jsonl"):
        if r["s"] == 3400 and r["i"] == 92:
            baseline = board(r)
        if r["s"] == 3400 and r["i"] == 94:
            end = board(r)
        if r["i"] == 93:
            options[r["s"]] = board(r)
    partition = groups(mask, baseline[4])
    check([p.bit_count() for p in partition] == [4, 4], "Wrong first query")
    table, log, first_totals, totals = [], [], [0]*16, Counter()
    for s, mid in options.items():
        bit = hint(mid, partition)
        check(hint(*scramble(mid, partition, 5700000000+s)) == bit, "Different private message")
        panels = (baseline, mid, end)
        values = by_sets(witness["chosen"], panels)
        success, inverted = 0, 0
        for signs in product((0, 1), repeat=3):
            path = transact(mask, panels, bit, signs)
            inverse = transact(mask, panels, 1-bit, signs)
            success += int(path[-1][2] > 0)
            inverted += int(inverse[-1][2] > 0)
            if s in witness["worlds"]:
                log.append(dict(s=s, bit=bit, path=path, opposite=inverse))
        check(success == values[4 if bit else 11] and inverted == values[11 if bit else 4], "Bad protocol")
        if s in witness["worlds"]:
            check(success == 8 and inverted == 7, "Missing separation")
        first_totals = [x+y for x, y in zip(first_totals, values, strict=True)]
        totals.update(dict(delivered=success, inverted=inverted, optimum=max(values),
                           boards=1, zeros=int(not bit), exact=int(success == max(values)),
                           both=int(values[4] == values[11] == 8), neither=int(max(values) < 8)))
        table.append(dict(s=s, bit=bit, wins=success, opposite=inverted, best=max(values)))
    check(len(log) == 16 and len(table) == 384, "Missing conditions")
    seal("signals.jsonl", journal(table), write)
    hashes = source_hashes(HOME, ["proofs.json", "one_bit.py", "signals.jsonl"])
    seal("signal.json", encode(dict(hashes=hashes, summary=totals, pair=log, fixed=first_totals)), write)
    print("One-bit extension", digest("signal.json"), totals, "best fixed", max(first_totals))
