"""Build a calibrated 16-family example where hiding the wiring costs an extra copy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from itertools import combinations, permutations
from math import factorial
from random import Random

from replay_stock import observed
from stock_model import build, independent, insist, links


# An external letter with index k+1 has frequency 2^k.
ODD = (1 << 2) | (1 << 4)
EVEN = (1 << 3) | (1 << 5)
QUESTIONS = tuple((3+i, (i+step) % 3, step == 0) for i in range(3) for step in range(2))
CONTROL = (3, 2)


def allowed(perm):
    return all(((perm[q] ^ perm[i]).bit_length() in (1, 3)) == yes for q, i, yes in QUESTIONS)


def complete_supports(answer=None):
    """Pin address 0 by translation. All 10 unused names can permute freely."""
    table = [[3 if q == i else 0 for i in range(16)] for q in range(16)]
    count = 0
    for tail in permutations(range(1, 16), 5):
        perm = (0,)+tail
        if not allowed(perm):
            continue
        if answer is not None:
            q, i = CONTROL
            if ((perm[q] ^ perm[i]).bit_length() in (1, 3)) != answer:
                continue
        count += 1
        unused = set(range(16))-set(perm)
        # Entries (q,6) stand for q and any untouched name. The
        # entry (6,7) stands for any two distinct untouched names.
        for q, i in combinations(range(6), 2):
            table[q][i] |= 2 << (perm[q] ^ perm[i]).bit_length()
        for q in range(6):
            for y in unused:
                table[q][6] |= 2 << (perm[q] ^ y).bit_length()
        for y, z in combinations(unused, 2):
            table[6][7] |= 2 << (y ^ z).bit_length()
    for q, i in combinations(range(16), 2):
        if q >= 6:
            table[q][i] = table[6][7]
        elif i >= 6:
            table[q][i] = table[q][6]
        table[i][q] = table[q][i]
    # Address permutations give each wiring the same 2^15 multiplicity.
    total, remainder = divmod(count*16*factorial(10), 1 << 15)
    insist(not remainder and total, "Fractional or empty wiring population")
    return tuple(map(tuple, table)), total


def examples(table, answer=None):
    """Produce complete witnesses for every entry without fixing any address."""
    rng = Random(12141616)
    absent = [list(row) for row in table]
    for q in range(16):
        absent[q][q] = 0
    saved = []
    for _ in range(100000):
        order = rng.sample(range(16), 16)
        # Independent computation of a letter by counting leaves in
        # the smallest dyadic interval containing both addresses.
        address = [format(j, "04b") for j in order]
        def letter(q, i):
            return 5-next(k for k in range(4) if address[q][k] != address[i][k])
        if not all((letter(q, i) in (2, 4)) == yes for q, i, yes in QUESTIONS):
            continue
        if answer is not None and ((letter(*CONTROL) in (2, 4)) != answer):
            continue
        useful = False
        for q, i in combinations(range(16), 2):
            bit = 1 << letter(q, i)
            insist(table[q][i] & bit, "Unexpected address")
            if absent[q][i] & bit:
                absent[q][i] ^= bit
                absent[i][q] ^= bit
                useful = True
        if useful:
            saved.append(order)
        if not any(map(any, absent)):
            return saved
    raise ValueError("Incomplete witnesses")


def chart(rig, order, blocks, rng):
    """Fresh local alphabets, using one legal assignment replicated across blocks."""
    n = 16*blocks
    perm = [16*g+v for g in range(blocks) for v in order]
    insist(sorted(perm) == list(range(n)), "Invalid assignment")
    level = [sorted(rng.sample(range(256), n.bit_length()+1)) for _ in range(n)]
    for names in level:
        rng.shuffle(names)
        names[:2] = sorted(names[:2])
    rows = tuple(bytes(level[q][x % 2 if x//2 == q else
                       1+(perm[x//2] ^ perm[q]).bit_length()] for q in range(n))
                 for x in range(2*n))
    raw = rig.store(rows)
    decode = []
    for column in zip(*raw):
        counts = Counter(column)
        insist(sorted(counts.values()) == [1]+[1 << h for h in range(n.bit_length())],
               "Wrong local frequencies")
        decode.append({z: h for h, z in enumerate(sorted(counts, key=lambda v: (counts[v], v)))})
    return tuple(tuple(decode[q][letter] for q, letter in enumerate(row)) for row in raw)


def packed(table, blocks):
    return tuple(tuple(table[q % 16][i % 16] if i//16 == q//16 else
                       2 << (16*((q//16) ^ (i//16))).bit_length()
                       for i in range(16*blocks)) for q in range(16*blocks))


def obstruction(table, group):
    """A common intermediate family links every exterior answer."""
    centers = []
    for q, row in enumerate(table):
        others = [i for i in group if i != q]
        center = next((i for i in others if all(row[i] & row[j] for j in others)), None)
        if center is None:
            return None
        centers.append(center)
    return centers


def measure(replay):
    rng = Random(12147654)
    overall = {}
    raw = 0
    for answer in (None, False, True):
        table, population = complete_supports(answer)
        examples16 = examples(table, answer)
        facts = links(table)
        triples = list(independent(facts, range(16), 3))
        insist(triples == [(0, 1, 2), (3, 4, 5)] and
               not list(independent(facts, range(16), 4)), "Wrong independence number")
        centers = [obstruction(table, t) for t in triples]
        if answer is None:
            insist(all(centers) and all(build(table, t) is None for t in triples),
                   "A triple can split uniformly")
            expected = set(combinations(triples[0], 2)) | set(combinations(triples[1], 2))
            insist(set(facts) == expected, "Unexpected extra separations")
            original = set(facts)
            raw = population
        else:
            insist(set(facts) == original and not centers[0], "Control changed the pair graph")
            raw -= population
        records = {}
        for blocks in ((1, 2) if answer is None else (1,)):
            actual = [chart(replay.lab.rig, order, blocks, rng) for order in examples16]
            for c in actual:
                for g in range(blocks):
                    for q, i, yes in QUESTIONS:
                        letter = c[32*g+2*i][16*g+q]
                        insist(bool(ODD & (1 << letter)) == yes, "Off transcript")
                    if answer is not None:
                        q, i = CONTROL
                        insist(bool(ODD & (1 << c[2*i][q])) == answer, "Control leakage")
            observed_table = observed(actual)
            expected_table = packed(table, blocks)
            base = tuple(16*b+i for b in range(blocks) for i in triples[0])
            same = tuple(16*b+i for b in range(blocks) for i in (0, 1)) if answer is None else base
            if answer is None:
                for g in range(blocks):
                    for t in triples:
                        insist(obstruction(observed_table, [16*g+i for i in t]),
                               "Upper block revealed an inner split")
            changing = replay.measure(expected_table, observed_table, base, equal=False, width=16)
            hidden = replay.measure(expected_table, observed_table, same, width=16)
            insist(changing["base"] == 29*blocks and
                   hidden["base"] == (30 if answer is None else 29)*blocks, "Incorrect gap")
            records[blocks] = dict(changing=changing, hidden=hidden)
        overall["initial" if answer is None else ("yes" if answer else "no")] = dict(
            wirings=population, examples=[bytes(a).hex() for a in examples16],
            pairs=[[i, j, *qs] for (i, j), qs in sorted(facts.items())], centers=centers,
            groups=records)
    insist(raw == 0, "Extra question failed to partition the full population")
    return overall
