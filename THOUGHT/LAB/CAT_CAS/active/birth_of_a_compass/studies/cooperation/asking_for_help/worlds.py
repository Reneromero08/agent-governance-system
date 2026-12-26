"""Find the prescribed partitions and price every deterministic message alphabet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from collections import Counter
from itertools import combinations, product

from panels import HOME, PREV, TRAIN, check, digest, encode, public, read, rows, seal, source_hashes

FIRST = (15, 51, 85)
WORLDS = {
    "together": (23, 43, 60, 90, 102, 105),
    "overlap": (30, 45, 54, 57, 86, 89),
    "exclusive": (53, 29, 27, 60, 90, 102),
}


def columns(words, order):
    return tuple(sum(((words[h] >> j) & 1) << n for n, h in enumerate(order)) for j in range(16))


def projections():
    """Find three independent splits and a distinct recorded source for each middle mask."""
    selected = read(PREV/"two_futures.json")["chosen"]
    panel = rows(TRAIN)
    for row in panel:
        words = public(row)
        for sites in combinations(range(16), 3):
            codes = [sum(((w >> j) & 1) << (2-r) for r, j in enumerate(sites)) for w in map(words.__getitem__, selected)]
            if len(set(codes)) == 8:
                order = [selected[codes.index(7-n)] for n in range(8)]
                check(tuple(columns(words, order)[j] for j in sites) == FIRST, "Changed first partition")
                first = dict(stream=row["s"], sensor=row["i"], sites=sites, rows=order)
                break
        else:
            continue
        break
    else:
        raise ValueError("No cube coordinates")
    remaining = set().union(*WORLDS.values())
    records = {}
    for row in panel:
        cols = columns(public(row), order)
        for j, z in enumerate(cols):
            if z in remaining:
                records[str(z)] = [row["s"], row["i"], j]
                remaining.remove(z)
                break
        if not remaining:
            break
    check(not remaining, "Missing earlier board")
    return first, records


def wins(a, middle, last):
    def answer(mask, col):
        return mask & col, mask & ~col
    def final(mask):
        return max(sum(int(bool(part)) for part in answer(mask, l)) for l in last)
    return sum(max(sum(final(rest) for rest in answer(group, m)) for m in middle)
               for group in answer(255, a))


def books(matrix):
    n = len(matrix[0])
    return [[sum(max(row[i] for i in actions) for row in matrix)
             for actions in combinations(range(n), k)] for k in range(1, 4)]


def old_control():
    data = read(PREV/"two_futures.json")
    columns_by_id = {}
    from panels import DEV
    targets = [(3400, 92), (3400, 94), *((s, 93) for s in data["worlds"])]
    for row in rows(DEV):
        key = row["s"], row["i"]
        if key in targets:
            columns_by_id[key] = columns(public(row), data["chosen"])
    first, last, a, b = (columns_by_id[key] for key in targets)
    scores = [[wins(x, board, last) for x in first] for board in (a, b)]
    check(scores == data["middle_values"], "Earlier conflict changed")
    solo, pair, _ = map(max, books(scores))
    # A constant hint forces the same first action on both worlds.
    blind = max(sum(row[policy[0]] for row in scores) for policy in product(range(16), repeat=2))
    check([solo, pair, blind] == [15, 16, 15], "Earlier bit changed")
    return dict(solo=solo, pair=pair, blind=blind)


def verify(write=False):
    first, mid = projections()
    report = {}
    for name, boards in WORLDS.items():
        table = [[wins(a, [b], FIRST) for a in FIRST] for b in boards]
        profiles = [Counter(v) for v in zip(*table, strict=True)]
        check(all(x == {6: 2, 8: 4} for x in profiles), "Different marginal")
        maxima = [{i for i, v in enumerate(row) if v == max(row)} for row in table]
        choices = books(table)
        points = list(map(max, choices))
        target = sum(map(max, table))
        report[name] = dict(middle=boards, values=table, counts=choices, best=points,
                            winners=list(map(sorted, maxima)), target=target, messages=points.index(target)+1,
                            pairwise=all(bool(a & b) for a, b in combinations(maxima, 2)),
                            common=sorted(set.intersection(*maxima)))
    check([report[n]["best"] for n in WORLDS] == [[44]*3, [44, 48, 48], [44, 46, 48]], "Price changed")
    check(report["overlap"]["pairwise"] and not report["overlap"]["common"], "Missing obstruction")
    hashes = source_hashes(HOME, ["results.json", "worlds.py", "../steering_inquiry/two_futures.json"])
    record = dict(hashes=hashes, projections=dict(first_and_last=first, middle=mid),
                  families=report, earlier=old_control())
    seal("worlds.json", encode(record), write)
    print("Exact", [x["best"] for x in report.values()], digest("worlds.json"))
    return record
