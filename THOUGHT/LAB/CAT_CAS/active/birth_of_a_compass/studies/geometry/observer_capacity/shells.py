"""Build anonymous calibration records and actual tree witnesses on the catalytic tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from functools import reduce
from hashlib import sha256
from itertools import permutations
import json
from operator import or_
from pathlib import Path
from random import Random
import sys

from capacity import Policy, check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"collective_obstruction"))
from octets import Bench, bench, pop, read_chart


class Loan:
    def __init__(self, seed):
        self.rig = Bench(seed)
        self.digest = sha256()

    def carry(self, value):
        raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("ascii")
        got, = self.rig.store((raw,))
        check(raw == got, "Tape drift")
        self.digest.update(sha256(got).digest())
        return json.loads(got)

    def policy(self, plan):
        f, q, stock, tests, words = self.carry(
            (plan.f, plan.q, plan.stock, plan.tests, plan.words))
        return Policy(f, q, tuple(stock), tuple(tests), tuple(words))

    def receipt(self):
        return dict(packets=self.digest.hexdigest(), tape=pop.receipt(self.rig.tape),
                    registration=self.rig.archive["tape"])


def partitions(h):
    if h == 0:
        yield ()
        return
    for old in partitions(h-1):
        yield old+((h,),)
        for i, part in enumerate(old):
            yield old[:i]+(part+(h,),)+old[i+1:]


def crosses(parts):
    return max(map(min, parts)) < min(map(max, parts))


def shells(parts):
    """Family zero receives the disclosures. Level k has 2^(k-1) positions."""
    return [tuple(a for k in group for a in range(1 << (k-1), 1 << k)) for group in parts]


def letters(left, right):
    values = set()
    for a in left:
        for b in right:
            if a == b:
                values.update(range(1, a))
            else:
                values.add(max(a, b))
    return sum(1 << (1+k) for k in values)


def tree(parts):
    types = [(0,)]
    for part, group in zip(parts, shells(parts), strict=True):
        types.extend([part]*len(group))
    # Except at the diagonal, possible letters depend only on the two
    # disclosed level sets. Allow all bijections within each part.
    pairs = {(a, b): letters(a, b) for a in set(types) for b in set(types)}
    return [[3 if i == p else pairs[a, b] for i, b in enumerate(types)]
            for p, a in enumerate(types)]


def community(t, broken=False):
    """Three peers per class. Supports meet pairwise but share no letter overall."""
    n = 1+3*t
    table = [[3 if i == p else 4 for i in range(n)] for p in range(n)]
    for j in range(t):
        for x in range(3):
            table[0][1+3*j+x] = (7 ^ (1 << x)) << (2+3*j)
    if broken:
        table[0][1:4] = [4, 12, 8]
    return table


def anonymous(table, rng, loan):
    """The row owner retains its two private choices. Rename all external letters."""
    n = len(table)
    names = rng.sample(range(n), n)
    rows = [None]*n
    for p, row in enumerate(table):
        labels = [k for k in range(2, max(row).bit_length()) if reduce(or_, row) >> k & 1]
        rename = dict(zip(labels, rng.sample(labels, len(labels)), strict=True))
        code = {mask: 3 if mask == 3 else
                sum(1 << new for k, new in rename.items() if mask >> k & 1) for mask in set(row)}
        values = [0]*n
        for i, mask in enumerate(row):
            values[names[i]] = code[mask]
        rows[names[p]] = values
    return loan.carry(rows), names


def all_small(parts):
    """Anchor the pivot at zero and enumerate every legal placement of other names."""
    groups = shells(parts)
    n = 1+sum(map(len, groups))
    allowed = [set()] + [set(g) for g in groups for _ in g]
    result = [[3 if i == p else 0 for i in range(n)] for p in range(n)]
    count = 0
    for row in permutations(range(1, n)):
        if any(a not in allowed[i] for i, a in enumerate(row, 1)):
            continue
        count += 1
        perm = (0,)+row
        for p, a in enumerate(perm):
            for i, b in enumerate(perm):
                if i != p:
                    result[p][i] |= 1 << (1+(a ^ b).bit_length())
    check(result == tree(parts), "Shell formula disagrees with brute force")
    return count


def witness_library(loan):
    """Cover the common outside letters and every pivot support by physical charts."""
    parts = ((1, 4), (2, 5), (3, 6))
    groups = shells(parts)
    rng, digest = Random(12171851), sha256()
    table = tree(parts)
    observed = [[0]*64 for _ in range(64)]
    addresses = set()
    for moving, group in enumerate(groups):
        for shift in range(len(group)):
            for parity in (0, 1):
                perm = [0]
                for j, g in enumerate(groups):
                    k = shift if j == moving else parity*(1 << j)
                    perm.extend(g[k:]+g[:k])
                addresses.add(bytes(perm))
    for perm in sorted(addresses):
        chart = read_chart(perm, loan.rig, rng, digest)
        for p, row in enumerate(observed):
            for i in range(64):
                received = (1 << chart[2*i][p]) | (1 << chart[2*i+1][p])
                check(received & ~table[p][i] == 0, "Witness left the calibration class")
                row[i] |= received
    check(observed[0] == table[0], "Missing pivot letters")
    start = 1
    for j, g in enumerate(groups):
        # Families are consecutive in the table. The group contains addresses.
        for p in range(start, start+len(g)):
            check(all(i == p or observed[p][i] >> (j+5) & 1 for i in range(64)),
                  "Missing outside witness")
        start += len(g)
    return dict(charts=len(addresses), digest=digest.hexdigest())
