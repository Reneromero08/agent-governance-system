"""Test anonymous schedules, including matched causal interventions on a full grid.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from random import Random

from game import search
from planner import HERE, check, design, infer
from coordinate_cases import (Loan, anonymous, arcs, bench, degree, generate, independent,
                              points)
from validation_grid import marker_check, replay, verify

SEED = 12190100


def sources():
    paths = ("PROTOCOL.md", "experiment.py", "coordinate_cases.py", "planner.py",
             "validation_grid.py", "game.py", "../observer_capacity/packing_proof.json")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in paths}


def solve(sizes, edges, members, seed, loan, totals, faults, concrete=()):
    table, names = anonymous(generate(sizes, edges, members), Random(seed), loan)
    record = infer(table)
    check(record is not None, "Missed coordinates")
    check(set(record.axes) == set(names[:len(sizes)]), "Wrong receivers")
    check(record.edges == {(names[i], names[j]) for i, j in edges}, "Bad dependencies")
    check(tuple(len(record.alphabets[names[i]]) for i in range(len(sizes))) == sizes,
          "Wrong alphabet sizes")
    plans, rows = [], []
    for f in faults:
        plan = design(table, record, f, loan)
        totals.update(verify(table, plan))
        optimum, unblocked = independent(sizes, edges, f)
        check(sum(plan.stock) == len(members)*(2*f+1)+optimum, "Order price")
        row = dict(f=f, copies=sum(plan.stock), surcharge=optimum-unblocked,
                   screened=[names.index(i) for i in plan.screen],
                   order=[names.index(i) for i in plan.order],
                   widths=[plan.stock[i] for i in names[:len(sizes)]])
        if f in concrete:
            row["replay"] = replay(table, plan)
            totals["assignments"] += row["replay"]["assignments"]
        plans.append(plan)
        rows.append(row)
    totals["tables"] += 1
    return table, names, plans, rows


def census(loan):
    sizes_by_r, totals = {}, Counter()
    for r in (2, 3, 4):
        sizes = (6,)*r
        members = points(sizes)
        degree_groups = defaultdict(dict)
        distribution = Counter()
        for bits in range(1 << (r*(r-1))):
            edges = arcs(r, bits)
            _, _, _, rows = solve(sizes, edges, members, SEED+10000*r+bits, loan, totals,
                                  range(3))
            fees = [row["surcharge"] for row in rows]
            check(fees[0] == fees[1] and fees[2] == 0, "Six-letter prediction")
            distribution[fees[1]] += 1
            degree_groups[degree(r, edges)].setdefault(fees[1], sorted(edges))
        mixed = [(deg, witness) for deg, witness in degree_groups.items() if len(witness) > 1]
        sizes_by_r[r] = dict(histogram=dict(distribution), degree_groups=len(degree_groups),
                             mixed=len(mixed), example=next(iter(mixed), None))
        print("observers", r, dict(distribution), "mixed", len(mixed), flush=True)
    return dict(sizes=sizes_by_r, totals=dict(totals))


def contrast(loan):
    sizes = (6, 6)
    members, totals, cases = points(sizes, "full"), Counter(), []
    for seed in (SEED+1, SEED+2):
        base, ids, plans, one = solve(sizes, {(0, 1)}, members, seed, loan, totals,
                                      range(3), (0, 1))
        hard, names, other, two = solve(sizes, {(0, 1), (1, 0)}, members, seed, loan, totals,
                                        range(3), (0, 1))
        diffs = [(p, i) for p in range(len(hard)) for i in range(len(hard))
                 if base[p][i] != hard[p][i]]
        check(ids == names and diffs == [(ids[0], ids[1])], "Unmatched intervention")
        check([one[1]["copies"], two[1]["copies"]] == [116, 117], "Wrong quote")
        # Which exact letters of the new support cause divergent transcripts?
        p, i = diffs[0]
        test = plans[1].tests[p][0]
        yes, no = hard[p][i] & test, hard[p][i] & ~test
        check(yes and no and plans[1].order[0] == p and not plans[1].screen,
              "First query remained stable")
        try:
            verify(hard, plans[1])
        except ValueError as error:
            check(str(error) == "Wiring-dependent question", "Wrong rejection")
        else:
            raise ValueError("Leaky transfer accepted")
        # Reverse transfer still works on every smaller support at unchanged stock.
        verify(base, other[1])
        cases.append(dict(seed=seed, one_way=one, reciprocal=two,
                          policies=[asdict(p[1]) for p in (plans, other)],
                          failure=dict(receiver=p, target=i, test=test,
                                       old=base[p][i], new=hard[p][i], one=yes, zero=no)))
    return dict(cases=cases, totals=dict(totals))


def extension(loan):
    totals, examples = Counter(), []
    for j, (sizes, edges, fill, concrete) in enumerate([
            ((6, 4, 4), {(0, 1), (1, 0), (0, 2), (2, 0)}, "full", (1,)),
            ((10, 10), arcs(2, 3), "axes", (2,)),
            ((2, 2), arcs(2, 3), "full", (3,)),
            ((2, 4, 6, 8, 10, 12, 14, 16), arcs(8, (1 << 56)-1), 27, ()),
            ((6,)*10, {(i, (i+1) % 10) for i in range(10)}, "axes", ()),
            ((6, 6, 6), arcs(3, 63), "full", ())]):
        members = points(sizes, fill, SEED+7+j)
        _, _, _, rows = solve(sizes, edges, members, SEED+10+j, loan, totals, range(4), concrete)
        examples.append(dict(sizes=sizes, edges=sorted(edges), peers=len(members), rows=rows))
    rng = Random(SEED+50)
    sampled, charges = 0, Counter()
    for r in range(5, 10):
        for j in range(20):
            sizes = tuple(2*rng.randint(1, 10) for _ in range(r))
            edges = arcs(r, rng.getrandbits(r*(r-1)))
            members = points(sizes, j, SEED+2000*r+j)
            _, _, _, rows = solve(sizes, edges, members, SEED+4000*r+j, loan, totals, range(4))
            sampled += 1
            for row in rows:
                charges[str((row["f"], row["surcharge"]))] += 1
    return dict(totals=dict(totals), named=examples, sampled=sampled, charges=dict(charges))


def outside(loan):
    rng = Random(SEED+75)
    cases = {}
    sizes = (6, 6)
    members = points(sizes)
    for name, table in [
            ("missing", generate(sizes, set(), members[1:])),
            ("duplicate", generate(sizes, set(), members+members[:1])),
            ("odd", generate((3, 6), set(), points((3, 6)))),
            ("partial", generate(sizes, set(), members))]:
        if name == "partial":
            table[0][1] = 12
        panel, _ = anonymous(table, rng, loan)
        check(infer(panel) is None, "Accepted "+name)
        cases[name] = "declined"
    return cases


def games():
    rows = []
    for bits in range(4):
        sizes = (2, 2)
        members = points(sizes)
        edges = arcs(2, bits)
        for f in range(2):
            row = search(generate(sizes, edges, members), f)
            price = independent(sizes, edges, f)[0]+len(members)*(2*f+1)
            check(row["minimum"] == price, ("Game differs", bits, f))
            rows.append(dict(f=f, edges=sorted(edges), **row))
    return rows


def evaluate():
    pinned, loan = sources(), Loan(SEED)
    controls = outside(loan)
    matched = contrast(loan)
    print("matched", matched["totals"], flush=True)
    sweep = census(loan)
    wide = extension(loan)
    print("graphs", sweep["totals"], "mixed sizes", wide["totals"], flush=True)
    exact = games()
    print("states", sum(row["states"] for row in exact), flush=True)
    check(sources() == pinned, "Changed input during run")
    return dict(sources=pinned, marker_cases=marker_check(), refused=controls,
                contrast=matched, graphs=sweep, extension=wide, games=exact, receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"results.json"), options.write)
    print(report["receipt"])
