"""Price missing-cell panels and compare the reduced search with raw adaptive games.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations, product
from math import comb
from random import Random
import sys

from project import HERE, check
import project
import conditional
from audit_plan import projected, deferred, replay
from game import search
from coordinate_cases import Loan, anonymous, bench, generate, points

sys.path.insert(0, str(HERE.parent / "partial_overlap"))
from partial import best_order, infer

SEED = 12192000


def sources():
    names = ("PROTOCOL.md", "experiment.py", "project.py", "conditional.py",
             "audit_plan.py", "../partial_overlap/results.json")
    return {s: sha256((HERE/s).read_bytes()).hexdigest() for s in names}


def run(table, f, loan, stats, save=False, play=True):
    plan, work = project.design(table, f, loan)
    nodes = projected(table, plan)
    stats.update(plans=1, states=work["states"], nodes=nodes)
    result = dict(copies=sum(plan.stock), kept=len(plan.low), states=work["states"])
    if play:
        trial = replay(table, plan, project.respond)
        stats["replays"] += trial["assignments"]
        result["replay"] = trial
    if save:
        result.update(plan=asdict(plan), attempts=work["banks"])
    return result


def cell(axis, value, other):
    return (value, other) if axis == 0 else (other, value)


def pair(k, holes):
    locations = [u for u in product(range(k), repeat=2) if u not in holes]
    return generate((k, k), {(0, 1), (1, 0)}, locations)


def case(k, diagonal):
    if diagonal:
        return {(i, i) for i in range(k)}
    return {(0, 0), (1, 1), (1, 2), (2, 1), (2, 2)} | {(i, i) for i in range(5, k)}


def grids(loan):
    stats, rows = Counter(), []
    for f in (1, 2, 3):
        k = (1 << (f+1))+1
        for diagonal in (True, False):
            holes = case(k, diagonal)
            expected = (k*k-k+2)*(2*f+1)+2+int(not diagonal)
            for j in range(2 if f == 1 else 1):
                seed = SEED+100*f+j
                panel, _ = anonymous(pair(k, holes), Random(seed), loan)
                grid = conditional.design(panel, f, loan)
                coverage = deferred(panel, grid)
                check(sum(grid.stock) == expected, "Conditional price")
                trial = replay(panel, grid, conditional.respond, None if f == 1 else seed)
                row = dict(f=f, k=k, seed=seed, diagonal=diagonal, copies=expected,
                           paths=coverage, replay=trial)
                stats.update(peer_paths_checked=coverage, conditional_plans=1)
                stats["replays" if f == 1 else "sampled"] += trial["assignments"]
                if f == 1:
                    row["search"] = run(panel, f, loan, stats, j == 0 and diagonal)
                    check(row["search"]["copies"] == expected, "Adaptive game disagrees")
                    if j == 0 and diagonal:
                        row.update(grid=asdict(grid), table=panel)
                        for a in (0, 1):
                            for x, y in combinations(range(5), 2):
                                check(any(all(cell(a, z, h) not in holes for z in (x, y))
                                          for h in range(5)), "Some static pair survived")
                        # Replace every route with the first four-letter code.
                        wrong = deepcopy(grid)
                        wrong.routes = [[w, grid.routes[0][1]] for w, _ in grid.routes]
                        try:
                            deferred(panel, wrong)
                        except ValueError as error:
                            check(str(error) == "Fiber collision", "Wrong failure")
                            row["negative"] = str(error)
                        else:
                            raise ValueError("Static code passed")
                        try:
                            replay(panel, wrong, conditional.respond)
                        except ValueError as error:
                            failure = error.args[0]
                            check(failure[0] in ("Decode", "Overspent"), "Wrong failure")
                            row["first_failure"] = list(failure[:3])+[list(failure[3])]
                        else:
                            raise ValueError("Bad code decoded all targets")
                rows.append(row)
    return dict(totals=dict(stats), rows=rows)


def census(loan):
    """Canonicalize by column permutations and sorting the row masks."""
    stats, outcomes, classes = Counter(), Counter(), {}
    maps = [tuple(sum(1 << perm[i] for i in range(5) if s >> i & 1)
                  for s in range(32)) for perm in permutations(range(5))]
    digest = sha256()
    for holes in combinations(range(25), 5):
        masks = [0]*5
        for h in holes:
            masks[h//5] |= 1 << (h % 5)
        key = min(tuple(sorted(row[x] for x in masks)) for row in maps)
        if key not in classes:
            cells = {(x, y) for x in range(5) for y in range(5) if key[x] >> y & 1}
            table, _ = anonymous(pair(5, cells), Random(SEED+600+len(classes)), loan)
            opt = run(table, 1, loan, stats)
            grid = conditional.design(table, 1, loan)
            deferred(table, grid)
            check(sum(grid.stock) == opt["copies"], "Grid disagreement")
            classes[key] = dict(masks=key, multiplicity=0, **opt)
        row = classes[key]
        row["multiplicity"] += 1
        covered = len({i//5 for i in holes}) == 5 or len({i % 5 for i in holes}) == 5
        check(row["copies"] == 69-int(covered), "Hole test")
        outcomes[str(row["copies"])] += 1
        digest.update(bytes([*holes, *key, row["copies"]]))
    check(sum(outcomes.values()) == comb(25, 5), "Missing pattern")
    return dict(totals=dict(stats), by_price=dict(outcomes), classes=list(classes.values()),
                digest=digest.hexdigest())


def ternary(loan):
    stats, prices, digest = Counter(), Counter(), sha256()
    core = points((3, 3))
    for mixed, x, y in product(range(16), range(4), range(4)):
        rest = [z for j, z in enumerate(product((1, 2), repeat=2)) if mixed >> j & 1]
        for anchored in (False, True):
            cells = core+rest+([(0, 0)] if anchored else [])
            table = generate((3, 3), set(), cells)
            table[0][1], table[1][0] = 4+8*x, 4+8*y
            seed = SEED+2000+mixed*16+4*x+y
            panel, _ = anonymous(table, Random(seed), loan)
            trial = run(panel, 0, loan, stats)
            price = trial["copies"]-len(cells)
            if anchored or not mixed:
                shape = infer(panel)
                check(shape and best_order(panel, shape, 0)[0] == price, "Previous result")
            full = all(any(all(cell(p, a, v) in cells for a in range(3))
                           for v in range(3) if table[1-p][p] & (4 << v))
                       for p in (0, 1))
            check(price == 5+int(full), ("Exploratory fiber test", mixed, x, y))
            prices["%s_%d" % ("anchored" if anchored else "missing", price)] += 1
            digest.update(bytes([mixed, x, y, anchored, price]))
    return dict(totals=dict(stats), by_axis_price=dict(prices), digest=digest.hexdigest())


def cover_cost(table):
    """Any two low families must differ at some third observer."""
    edges = [(i, j) for i, j in combinations(range(len(table)), 2)
             if all(row[i] & row[j] for k, row in enumerate(table) if k not in (i, j))]
    return min(v.bit_count() for v in range(1 << len(table))
               if all((v >> i | v >> j) & 1 for i, j in edges))


def cube(loan):
    stats, rows = Counter(), []
    for changed in range(4):
        base = generate((2,)*3, set(permutations(range(3), 2)), [(0,)*3, (1,)*3])
        for p in range(3-changed):
            base[p][(p+1) % 3], base[p][(p+2) % 3] = 4, 8
        bound = cover_cost(base)
        check(bound == (0, 2, 3, 3)[changed], "Pair bound")
        for j in (0, 1):
            panel, _ = anonymous(base, Random(SEED+3000+j), loan)
            for f in (0, 1):
                result = run(panel, f, loan, stats, save=(not changed and not j and f == 1))
                check(result["copies"] == len(panel)*(2*f+1)+bound, "Cover gap")
                if j == f == 0:
                    raw = search(panel, f)
                    check(raw["minimum"] == result["copies"], "Raw cube game")
                    result["raw"] = raw
                    stats["raw_states"] += raw["states"]
                rows.append(dict(f=f, changed=changed, shuffle=j, cover=bound, **result))
    return dict(rows=rows, totals=dict(stats))


def small(loan):
    stats, rows = Counter(), []
    # Include the case of no informative receivers and repeated locations.
    cases = [generate((2, 2), edges, points((2, 2)))
             for edges in (set(), {(0, 1), (1, 0)})]
    cases += [generate((2,), set(), [(0,), (1,), (1,)]),
              generate((), set(), [(), (), ()])]
    for j, base in enumerate(cases):
        panel, _ = anonymous(base, Random(SEED+4000+j), loan)
        for f in (0, 1):
            result = run(panel, f, loan, stats)
            raw = search(panel, f)
            check(raw["minimum"] == result["copies"], "Raw game disagrees")
            stats["raw_states"] += raw["states"]
            rows.append(dict(f=f, case=j, raw=raw, **result))
    return dict(totals=dict(stats), rows=rows)


def endgame():
    """Exactly one candidate setting outside a peer and its two private labels."""
    @cache
    def won(lives, left):
        if sum(x > 0 for x in lives) <= 1:
            return True
        if not left:
            return False
        # Up to complement every nonconstant question isolates one label.
        return any(all(won(tuple(max(0, x-int((j == i) != b))
                                 for j, x in enumerate(lives)), left-1) for b in (0, 1))
                   for i in range(3))

    costs = []
    for f in (1, 2, 3, 4):
        lives = (f+1, f, f)
        cost = next(n for n in range(4*f+1) if won(lives, n))
        costs.append(dict(f=f, stock=2*f+1, minimum=cost))
    check([z["minimum"] for z in costs] == [3, 6, 9, 12], "Unexpected endgame")
    return costs


def negative(loan):
    table = pair(5, case(5, True))
    changed = deepcopy(table)
    changed[0][2] |= 4 << 4
    changed[0][2] |= 4
    failures = []
    for routine, panel, f in ((project.design, table, 2), (project.design, changed, 1),
                              (conditional.design, table, 2)):
        try:
            routine(panel, f, loan)
        except ValueError as error:
            failures.append(str(error))
    check(len(failures) == 3, "Missed scope limit")
    return failures


def evaluate():
    pin = sources()
    loan = Loan(SEED)
    results = dict(sources=pin, endgame=endgame(), refused=negative(loan))
    for test in (census, ternary, grids, cube, small):
        row = test(loan)
        print(test.__name__, row["totals"], flush=True)
        results[test.__name__] = row
    check(sources() == pin, "Sources changed")
    results["receipt"] = loan.receipt()
    return results


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"results.json"), options.write)
    print(report["receipt"])
