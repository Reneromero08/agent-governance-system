"""Build the unchanged adversarial trees and check physical transcripts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
from itertools import accumulate, combinations, permutations
from random import Random
from struct import pack

from deploy import Plan, compile_plan, respond, check
from margin import build, decode, inspect
from coordinate_cases import anonymous, generate


def earlier(table, f, loan):
    """Expand exactly the old failing masks, including all off-path bits."""
    old = build(table, f, False, loan)

    def suffix(b, j=0, word=0):
        if j < len(old.masks[b]):
            return [old.owner, old.masks[b][j], suffix(b, j+1, word),
                    suffix(b, j+1, word+(1 << j))]
        owner, _, rivals = decode(old, b, word)
        if owner is not None:
            return ["label", owner]
        return next((["peer", i] for i, d in rivals if d == 0), ["empty"])

    tree = [old.owner, 3, suffix(0), suffix(1)]
    plan = Plan(f, old.stock, [old.owner], [], old.peers, tree)
    return compile_plan(table, plan, loan), inspect(old)


def force(table, plan, target, faults, reverse=True):
    """One adversarial path with the true physical serials, and no simulated oracle."""
    log, raw = [], []
    starts = list(accumulate(plan.stock, initial=0))
    pos = starts[:-1]
    i, x = divmod(target, 2)
    check(len(set(faults)) == len(faults) <= plan.f and
          all(0 <= s < starts[-1] for s in faults), "Fault schedule")

    def answer(p, mask):
        cell = 1 << x if p == i else table[p][i]
        check(mask & cell in (0, cell), "Exposed support")
        serial = pos[p]
        pos[p] += 1
        check(pos[p] <= starts[p+1], "Overdraw")
        bit = int(bool(mask & cell)) ^ int(serial in faults)
        raw.append([p, mask, bit, serial])
        return bit

    try:
        result = respond(plan, answer, log, reverse=reverse)
        check(result == target, "Wrong decision")
        outcome = "correct"
    except ValueError as exc:
        if reverse:
            raise
        outcome = str(exc)
    return dict(target=target, faults=faults, outcome=outcome, raw=raw, log=log)


def control(loan):
    from audit_plan import replay
    rows = []
    for f in (2, 3, 4):
        panel, _ = anonymous(generate((2,), set(), [(0,), (1,)]), Random(12192500+f), loan)
        plan, old = earlier(panel, f, loan)
        check(old["insufficient"] == 1, "No historical shortfall")
        result = replay(panel, plan, respond)
        rows.append(dict(f=f, price=sum(plan.stock), prior=old, replay=result))
        starts = list(accumulate(plan.stock, initial=0))
        if f == 2:
            target, faults = 2*plan.low[0], [starts[plan.axes[0]]]
            good = force(panel, plan, target, faults)
            bad = force(panel, plan, target, faults, reverse=False)
            check(bad["outcome"] == "Unfunded private margin", "Negative control survived")
            rows[-1].update(table=panel, good=good, disabled=bad)
        if f == 3:
            # The first suffix bit separates these ordinary targets.
            # A false yes from the other peer is the sole physical error.
            trial = force(panel, plan, 2*plan.low[0], [starts[plan.low[1]]])
            check(any(s[0] == "edge" and s[-1] == 2 for s in trial["log"]),
                  "No double reversal")
            rows[-1].update(table=panel, twice=trial)
    return rows


def cube(signals):
    base = generate((2,)*3, set(), [(0,)*3, (1,)*3])
    for (p, q), cell in zip(permutations(range(3), 2), signals, strict=True):
        base[p][q] = cell
    return base


def independent(table):
    """Largest set in which every pair has an exterior witness."""
    n = len(table)
    for size in range(n, -1, -1):
        for subset in combinations(range(n), size):
            if all(any(p != i and p != j and not (row[i] & row[j])
                       for p, row in enumerate(table)) for i, j in combinations(subset, 2)):
                return n-size
    raise ValueError("No independent set")


def by_columns(t):
    # For this named geometry only. A free observer has two
    # fixed signals, one at each of the two opposite coordinates.
    free = {j for j in range(3) if {t[i][j] for i in range(3) if i != j} == {4, 8}}
    ok = sum(t[3-i-j][i] != t[3-i-j][j] for i, j in combinations(free, 2))
    return 0 if ok == 3 else 1 if ok else 2 if free else 3


def samples(table, plan, seed):
    """Sample physical serials at every fault count for every target."""
    digest, n = sha256(), 0
    rng = Random(seed)
    universe = range(sum(plan.stock))
    for target in range(2*len(table)):
        for k in range(plan.f+1):
            for _ in range(3 if k else 1):
                faults = sorted(rng.sample(universe, k))
                record = force(table, plan, target, faults)
                digest.update(pack("<II", target, k))
                for x in faults:
                    digest.update(pack("<I", x))
                for row in record["raw"]:
                    digest.update(pack("<IIBI", *row))
                n += 1
    return dict(assignments=n, digest=digest.hexdigest())
