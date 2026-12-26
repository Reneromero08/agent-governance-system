"""Audit the packing price and the cost of learning which peer to retain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B packing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import replace
from functools import cache
from hashlib import sha256
from itertools import accumulate, combinations, permutations
from math import comb
from random import Random

from capacity import check, continue_after, discover
from disclosures import PARTS, SIZES, game, partial
from screen import compile_plan, positive, respond
from shells import HERE, Loan, anonymous, bench, community, tree
from validation import certify, lower

SEED = 12180700


def sources():
    paths = ("EXTENSION.md", "disclosures.py", "screen.py", "packing.py", "proof.json")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in paths}


def graph(k, bits):
    """Edge means overlapping supports. Give each edge its own shared letter."""
    n = k+1
    table = []
    for p in range(n):
        row = [3 if p == i else 1 << (2+i) for i in range(n)]
        peers = [i for i in range(n) if i != p]
        for b, (i, j) in enumerate(combinations(peers, 2)):
            if p or bits >> b & 1:
                extra = 1 << (2+n+b)
                row[i] |= extra
                row[j] |= extra
        table.append(row)
    return table


def optimum(k, bits):
    """Directly enumerate independent sets using graph bits, without any table."""
    edges = [pair for b, pair in enumerate(combinations(range(k), 2)) if bits >> b & 1]
    return max(s.bit_count() for s in range(1 << k)
               if all(not (s >> i & 1 and s >> j & 1) for i, j in edges))


def verify(table, plan, a, f):
    """Check every possible position of the first positive reply or no positive."""
    n = len(table)
    q = plan.ids[0]
    check(plan.core.f == f and plan.core.q == 0, "Incorrect inner game")
    check(sorted(plan.ids+plan.screens) == list(range(n)), "Not a partition")
    check(all(table[p][i] == 3 if p == i else table[p][i] > 0 and not table[p][i] & 3
              for p in range(n) for i in range(n)), "Membership leaks wiring")
    check(len(plan.ids) == a+1, "Packing size")
    for p, row in enumerate(table):
        peers = plan.ids[1:] if p == q else [i for i in range(n) if i != p]
        check(all(bool(row[i] & row[j]) == (p != q)
                  for i, j in combinations(peers, 2)), "Packing or outside overlap")
    check(sum(plan.stock) == lower(n, a, f), "Incorrect price")
    check(tuple(plan.stock[i] for i in plan.ids) == plan.core.stock, "Core shortfall")
    # After all screens say no, every screened target would need f+1 errors.
    # Read the actual cells here, even though design used a collapsed exterior.
    reduced = [[table[p][i] for i in plan.ids] for p in plan.ids]
    stats = certify(reduced, plan.core, a)
    eliminated = set()
    for j, owner in enumerate(plan.screens):
        check(plan.stock[owner] == 2*f+2, "Wrong screen supply")
        for r in range(f+1):
            first, active = positive(plan, j, r)
            # Count required flips for each family from the whole prefix.
            left = {i: f-(f+1 if i in eliminated else r if i == owner else 1)
                    for i in range(n)}
            live = {i: e for i, e in left.items() if e >= 0}
            check(first == owner and len(active) == len(live) and dict(active) == live,
                  "Wrong possible targets after yes")
            for i, e in active:
                used = r+1 if i == owner else 0
                # e indicators for each setting, then membership and private bit.
                # Owner is the default and only owes its private bit.
                check(used+2*e+1+(i != owner) <= plan.stock[i], "Screen shortfall")
            stats["positive_positions"] += 1
        eliminated.add(owner)
    stats["plans"] += 1
    return stats


def replay(table, plan):
    """Exhaust all labels and all allowed faulty serial numbers, even unused ones."""
    n = len(table)
    start = list(accumulate(plan.stock, initial=0))
    stage = cache(lambda y: continue_after(plan.core, y))
    width = max(max(row).bit_length()+7 for row in table)//8
    lengths, paths, digest = Counter(), Counter(), sha256()
    for label in range(2*n):
        target, x = divmod(label, 2)
        for k in range(plan.core.f+1):
            for bad in combinations(range(start[-1]), k):
                used = [0]*n
                trace = bytearray()
                reached = False

                def answer(p, mask):
                    nonlocal reached
                    index = start[p]+used[p]
                    used[p] += 1
                    check(used[p] <= plan.stock[p], "Execution overdraw")
                    cell = 1 << x if p == target else table[p][target]
                    check(cell & mask in (0, cell), "Transcript depends on wiring")
                    bit = int(bool(cell & mask)) ^ int(index in bad)
                    reached |= p == plan.ids[0] and mask == plan.core.tests[0]
                    trace.extend((p, bit))
                    trace.extend(mask.to_bytes(width, "little"))
                    return bit

                check(respond(plan, answer, stage) == label, ("Bad output", label, bad))
                digest.update(bytes([label, k, *bad])+trace)
                lengths[sum(used)] += 1
                paths["core" if reached else "yes"] += 1
    check(sum(lengths.values()) == 2*n*sum(comb(start[-1], j) for j in range(plan.core.f+1)),
          "Incomplete assignments")
    return dict(assignments=sum(lengths.values()), min=min(lengths), max=max(lengths),
                paths=dict(paths), digest=digest.hexdigest())


def graphs(loan):
    rng = Random(SEED+2)
    totals, data = Counter(), {}
    replays = []
    for k in range(2, 6):
        histogram = Counter()
        for bits in range(1 << comb(k, 2)):
            raw = graph(k, bits)
            table, names = anonymous(raw, rng, loan)
            a = optimum(k, bits)
            histogram[a] += 1
            for f in range(4):
                plan = compile_plan(table, f, loan)
                check(plan and (a == 1 or plan.ids[0] == names[0]), "Pivot mismatch")
                totals.update(verify(table, plan, a, f))
                # Three-vertex path. The middle support must be screened.
                if k == 3 and bits == 5:
                    check(plan.screens == (names[2],), "Wrong bridge")
                    replays.append(replay(table, plan))
        data[k] = dict(histogram)
        print("peers", k, "graphs by packing", histogram, flush=True)
    invalid = graph(3, 0)
    invalid[1][0], invalid[1][2] = 4, 8
    bad, _ = anonymous(invalid, rng, loan)
    check(compile_plan(bad, 1, loan) is None, "Missed two useful observers")
    return dict(counts=data, totals=dict(totals), path=replays, two_pivots="declined")


def previous(loan):
    totals = Counter()
    for t in range(1, 25):
        for j in range(2):
            seed = 12171800+800*t+300+109*j
            table, names = anonymous(community(t, broken=True), Random(seed), loan)
            check(discover(table) is None, "Original control changed")
            for f in range(4):
                plan = compile_plan(table, f, loan)
                check(plan and plan.ids[0] == names[0], "Missed path")
                totals.update(verify(table, plan, t+1, f))
            totals["recovered"] += 1
    return dict(totals)


def omissions():
    """Union all completions of selected small holes in the full assignment."""
    full = tree(PARTS)
    trials = {}
    for counts in [(8, 17, 35), (7, 18, 34), (9, 17, 36), (9, 18, 36)]:
        hidden = []
        start = 1
        for size, x in zip(SIZES, counts, strict=True):
            hidden.extend(range(start+x, start+size))
            start += size
        union = [[0]*64 for _ in range(64)]
        for m, perm in enumerate(permutations(hidden), 1):
            ids = list(range(64))
            for i, a in zip(hidden, perm, strict=True):
                ids[i] = a
            for p, v in enumerate(ids):
                for i, w in enumerate(ids):
                    union[p][i] |= full[v][w]
        check(union == partial(counts), "Incorrect partial support")
        trials[str(counts)] = m
    return trials


def sparse(loan):
    totals, data = Counter(), []
    for j in (0, 1):
        table, names = anonymous(partial((1, 1, 1)), Random(SEED+3+109*j), loan)
        for f in range(4):
            plan = compile_plan(table, f, loan)
            check(plan.ids[0] == names[0] and set(plan.ids[1:]) == {names[i] for i in (1, 10, 28)},
                  "Wrong representatives")
            totals.update(verify(table, plan, 3, f))
            if f == 1:
                check(sum(plan.stock) == 253, "Failed sparse prediction")
                play = replay(table, plan)
                totals["assignments"] += play["assignments"]
                q, peer = plan.ids[:2]
                cell = table[q][peer]
                tests = plan.core.tests
                changed = replace(plan.core, tests=(tests[0] ^ (cell & -cell),)+tests[1:])
                try:
                    verify(table, replace(plan, core=changed), 3, f)
                except ValueError as error:
                    check(str(error) == "Pivot leaks the wiring", "Wrong control failure")
                    play["corruption"] = str(error)
                else:
                    raise ValueError("Accepted unstable split")
                data.append(dict(retained=plan.ids, checks=tests, replay=play))
    return dict(totals=dict(totals), cases=data)


def evaluate():
    pinned = sources()
    loan = Loan(SEED)
    holes = omissions()
    sweep = graphs(loan)
    controls = previous(loan)
    print("prior controls", controls, flush=True)
    fresh = sparse(loan)
    print("sparse", fresh, flush=True)
    scores = game(loan, SEED+1)
    print("disclosures", scores["prices"], flush=True)
    check([(s["price"], s["retained"], s["guarantee"]) for s in scores["prices"][:2]]
          == [(126, 2, 36), (253, 3, 54)], "Disclosure prediction failed")
    check(pinned == sources(), "Sources changed")
    return dict(sources=pinned, graphs=sweep, controls=controls, omissions=holes, sparse=fresh,
                disclosures=scores, receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"packing.json"), options.write)
    print(report["receipt"])
