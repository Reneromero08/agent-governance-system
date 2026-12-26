"""Price partial coordinate overlaps from anonymous records and replay the plans.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price complementary measurements under partial overlap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations, product
from random import Random

from partial import HERE, check, design, infer
from checks import all_orders, replay, verify
from game import search
from coordinate_cases import Loan, anonymous, bench, generate, points

SEED = 12191200


def sources():
    names = ("PROTOCOL.md", "partial.py", "checks.py", "experiment.py",
             "../distributed_capacity/comparison.json")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in names}


def build(sizes, supports, members):
    table = generate(sizes, set(), members)
    for (p, q), group in supports.items():
        table[p][q] = sum(4 << k for k in group)
    return table


def run(sizes, supports, members, seed, loan, totals, faults, actual=()):
    panel, names = anonymous(build(sizes, supports, members), Random(seed), loan)
    r = len(sizes)
    anchored = (0,)*r in members
    record = infer(panel)
    check(record and record.anchored == anchored and set(record.axes) == set(names[:r]),
          "Unknown coordinate system")
    check(tuple(len(record.alphabets[names[i]]) for i in range(r)) == sizes, "Sizes")
    rows, plans = [], []
    for f in faults:
        plan = design(panel, record, f, loan)
        totals.update(verify(panel, plan))
        expected = (2*f+1)*len(members)+all_orders(sizes, supports, anchored, f)
        check(sum(plan.stock) == expected, ("Order price", seed, f, expected))
        row = dict(f=f, copies=expected, merged=any(b[-1] for b in plan.blocks))
        if f in actual:
            trial = replay(panel, plan)
            totals["assignments"] += trial["assignments"]
            row["replay"] = trial
        rows.append(row)
        plans.append(plan)
    totals["panels"] += 1
    return panel, names, plans, rows


def pairs(loan):
    totals, rows = Counter(), []
    sizes = (6, 6)
    for a, b in product(range(1, 7), repeat=2):
        supports = {(0, 1): set(range(a)), (1, 0): set(range(b))}
        trials = []
        for j in (0, 1):
            seed = SEED+10*a+100*b+j
            _, _, plans, data = run(sizes, supports, points(sizes, "full"), seed,
                                    loan, totals, range(3), (1,))
            prices = [z["copies"] for z in data]
            check(prices == [42+int(min(a, b) > 4), 116+int(min(a, b) > 4), 192],
                  ("Pair threshold", a, b, prices))
            item = dict(seed=seed, prices=prices, replay=data[1]["replay"])
            if j == 0 and a == b and a in (4, 5):
                item["plan"] = asdict(plans[1])
            trials.append(item)
        _, _, _, star = run(sizes, supports, points(sizes), seed+2000, loan,
                            totals, range(3), (1,))
        check(star[1]["copies"] == 38+int(min(a, b) > 5), "Sparse exception")
        rows.append(dict(a=a, b=b, full=trials, sparse=star))
        if b == 6:
            print("first support", a, "completed", totals["assignments"], flush=True)
    return dict(totals=dict(totals), cases=rows)


def triple(loan):
    totals, rows = Counter(), []
    sizes = (6,)*3
    members = points(sizes)+[(0, 0, 0)]
    for seed in (SEED+5000, SEED+5001):
        runs = []
        for union in (3, 4, 5):
            supports = {(p, q): ({0, 1, 2} if q == (p+1) % 3 else {0, union-2, union-1})
                        for p, q in permutations(range(3), 2)}
            trial = run(sizes, supports, members, seed, loan, totals, range(3), (1,))
            check(trial[3][1]["copies"] == 60+(union > 4), "Wrong union threshold")
            runs.append(trial)
        easy, names, plans, _ = runs[0]
        hard, other, _, _ = runs[2]
        changed = [(p, i) for p in range(len(hard)) for i in range(len(hard))
                   if easy[p][i] != hard[p][i]]
        check(names == other and len(changed) == 3 and all(
            easy[p][i].bit_count() == hard[p][i].bit_count() == 3 for p, i in changed),
            "Unmatched stress")
        try:
            verify(hard, plans[1])
        except ValueError as error:
            check(str(error) == "Wiring leak", "Incorrect negative control")
        else:
            raise ValueError("Wrong transfer succeeded")
        rows.append(dict(seed=seed, changed=changed, transfer="Wiring leak",
                         outcomes=[trial[3] for trial in runs]))
    return dict(totals=dict(totals), cases=rows)


def ternary(loan):
    sizes = (3,)*3
    totals, hist = Counter(), Counter()
    letters = [{0}, {0, 1}, {0, 2}, {0, 1, 2}]
    for i, options in enumerate(product(letters, repeat=6)):
        supports = dict(zip(permutations(range(3), 2), options, strict=True))
        for anchored in (True, False):
            members = points(sizes)+([(0,)*3] if anchored else [])
            _, _, _, rows = run(sizes, supports, members, SEED+10000+i,
                                loan, totals, range(3))
            hist[str((anchored, *(z["copies"] for z in rows)))] += 1
    check(sum(hist.values()) == 8192, "Missing support assignment")
    return dict(totals=dict(totals), prices=dict(hist))


def mixed(loan):
    rng = Random(SEED+8)
    totals, savings, examples = Counter(), Counter(), []
    for r in range(2, 8):
        for j in range(12):
            sizes = tuple(rng.randint(2, 16) for _ in range(r))
            supports = {(p, q): {0} | {x for x in range(1, sizes[p]) if rng.randrange(3) == 0}
                        for p, q in permutations(range(r), 2)}
            anchored = bool(j % 2)
            members = points(sizes, j if anchored else "axes", SEED+100*r+j)
            if anchored and (0,)*r not in members:
                members.append((0,)*r)
            _, _, _, rows = run(sizes, supports, members, SEED+20000+100*r+j,
                                loan, totals, range(4))
            for row in rows:
                savings[str((row["f"], anchored, row["merged"]))] += 1
    for j, (sizes, f, level) in enumerate([((5, 7), 2, 4), ((2, 3), 3, 2)]):
        members = points(sizes)+[(0,)*2]
        supports = {ij: set(range(level)) for ij in ((0, 1), (1, 0))}
        _, _, _, rows = run(sizes, supports, members, SEED+24000+j, loan,
                            totals, (f,), (f,))
        examples.append(dict(sizes=sizes, size=level, trial=rows[0]))
    return dict(totals=dict(totals), counts=dict(savings), examples=examples)


def small():
    rows = []
    for sizes, anchor, f in [((2, 2), False, 1), ((3, 3), False, 0),
                              ((2, 3), True, 0), ((2, 3), False, 0)]:
        members = points(sizes)+([(0, 0)] if anchor else [])
        for k in (1, 2):
            supports = {(0, 1): set(range(k)), (1, 0): set(range(k))}
            game = search(build(sizes, supports, members), f)
            check(game["minimum"] == len(members)*(2*f+1)+all_orders(sizes, supports, anchor, f),
                  "Direct game disagrees")
            rows.append(dict(sizes=sizes, anchor=anchor, f=f, size=k, **game))
    return rows


def negatives(loan):
    sizes = (4,)*3
    members = points(sizes)
    core = {ij: {0, 1} for ij in permutations(range(3), 2)}
    wrong = dict(core)
    wrong[0, 1] = {2, 3}
    trials = dict(disjoint=build(sizes, wrong, members),
                  unsupported=build(sizes, core, members+[(1, 1, 1)]),
                  missing=build(sizes, core, members[1:]+[(0, 0, 0)]),
                  duplicate=build(sizes, core, members+members[:1]))
    for panel in trials.values():
        check(infer(anonymous(panel, Random(SEED+6), loan)[0]) is None, "Bad scope")
    return sorted(trials)


def evaluate():
    pin, loan = sources(), Loan(SEED)
    refused = negatives(loan)
    triples = triple(loan)
    print("union intervention", triples["totals"], flush=True)
    grid = pairs(loan)
    tern = ternary(loan)
    print("three letters", tern, flush=True)
    wide = mixed(loan)
    print("mixed", wide["totals"], flush=True)
    games = small()
    print("exact game states", sum(x["states"] for x in games), flush=True)
    check(sources() == pin, "Inputs changed")
    return dict(sources=pin, refused=refused, triples=triples, grid=grid, ternary=tern,
                mixed=wide, games=games, receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"results.json"), options.write)
    print(report["receipt"])
