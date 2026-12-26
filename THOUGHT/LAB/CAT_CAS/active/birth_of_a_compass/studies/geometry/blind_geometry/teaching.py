"""Send four preparation indices and evaluate matched-budget controls exactly.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from blind import collisions, lesson, split_mask, student
from world import World, check


def pack(pairs):
    bits = 0
    for p in pairs:
        for i in p:
            check(0 <= i < 64, "Invalid preparation")
            bits = (bits << 6) | i
    return bits.to_bytes(3, "big")


def unpack(data):
    check(len(data) == 3, "Invalid message")
    bits = int.from_bytes(data,"big")
    return tuple((bits >> n) & 63 for n in (18,12,6,0))


def credit(winners, gold):
    return F(gold in winners, len(winners))


def expected(before, columns, gold, chosen):
    """Uniform over all pairs of within-class pairs in distinct classes."""
    groups = []
    for pairs in collisions(before):
        groups.append((before[pairs[0][0]], Counter(split_mask(columns,p) for p in pairs)))
    value = conditioned = F(0)
    count = limited = 0
    for (i,left),(j,right) in combinations(groups,2):
        for u, n in left.items():
            for v, m in right.items():
                # The strongest buttons separate both, one, or neither.
                wins = (u & v) or (u | v) or ((1 << len(columns))-1)
                score = F((wins >> gold) & 1, wins.bit_count())
                value += n*m*score
                count += n*m
                if {i,j} == chosen:
                    conditioned += n*m*score
                    limited += n*m
    uniform = F(1,len(columns))
    return (value/count if count else uniform,
            conditioned/limited if limited else uniform)


def transfer(teacher, before, columns, choice, seed):
    """Teacher and recipient share no token IDs or button order."""
    c = World(teacher.d, seed, bank=teacher.bank)
    base = c.before(c.bank,"bank")
    pairs = lesson(before, columns, choice)
    if pairs:
        data = pack(pairs)
        rows = unpack(data)
        check(base[rows[0]] == base[rows[1]] and base[rows[2]] == base[rows[3]]
              and base[rows[0]] != base[rows[2]], "Row alignment failed")
        results = c.columns([c.bank[i] for i in rows],"four_rows")
        winners = student(results)
        chosen = {base[i] for i in rows}
    else:
        data, chosen = b"", set()
        winners = list(range(len(c.options)))
    # Freeze the student's decision before computing any counterfactual.
    score = credit(winners,c.gold)
    calls = sum(c.tape.counts.values())
    controls = c.columns(c.bank,"counterfactual")
    random_pairs, shuffled = expected(base,controls,c.gold,chosen)
    if not pairs:
        shuffled = F(1,len(c.options))
    return dict(message_hex=data.hex(), calls=calls, score=score,
                random_pairs=random_pairs, shuffled=shuffled, tape=c.tape.receipt())
