"""Register anonymous path panels, optimize them and check actual assignments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
from random import Random

# Load the local checker before legacy modules add other experiment paths.
from witness import sample, verify
from cover import HERE, buy, channel_tree, check, respond
from enumerate_orders import scan
from resolve import solve
from audit_plan import replay
from coordinate_cases import Loan, anonymous, bench
from validate import inspect

SEED = 12201307


def alternate(m):
    return list(range(1, m, 2))+list(range(0, m, 2))


def panel(order, mask=None):
    m = len(order)
    check(sorted(order) == list(range(m)), "Ordering")
    ids = [i for i in range(m) if mask is None or mask >> i & 1]
    n = len(ids)+2
    table = [[3 if i == p else 4 for i in range(n)] for p in range(n)]
    for p, line in enumerate((list(range(m)), order)):
        table[p][1-p] = (1 << (m+3))-4
        for j, i in enumerate(ids, 2):
            table[p][j] = 12 << line.index(i)
    return table


def joined(m, size):
    return [i+j for i in range(0, m, size) for j in alternate(size)]



def sources():
    names = ("PROTOCOL.md", "experiment.py", "cover.py", "witness.py",
             "enumerate_orders.py", "../ambiguous_peers/proof.json")
    return {n: sha256((HERE/n).read_bytes()).hexdigest() for n in names}


def trial(loan, totals, raw, f, seed, expected, *, full=False, compare=False, detail=False):
    table, names = anonymous(raw, Random(seed), loan)
    if len(table) < 5:
        # One or both receivers may themselves become ordinary.
        plan, _ = solve(table, f, loan)
        inspect(table, plan)
        cert, depth = {}, None
        totals["tiny"] += 1
    else:
        plan, cert = buy(table, f, loan)
        check(plan is not None, ("No fitted cover", f, seed, len(table)))
        depth = verify(table, plan, cert)
        totals["certified"] += 1
        totals["retried"] += int(cert["attempts"] > 1)
    price = sum(plan.stock)
    check(price == (2*f+1)*len(table)+expected, ("Prediction", expected, price))
    if compare:
        old, stats = solve(table, f, loan)
        inspect(table, old)
        check(sum(old.stock) == price, "Projected search")
        totals["comparisons"] += 1
        totals["reference_states"] += stats["states"]
    report = replay(table, plan, respond) if full else sample(table, plan, seed)
    totals["exhaustive" if full else "sampled"] += report["assignments"]
    info = dict(copies=price, f=f, seed=seed, peers=len(table)-2,
                depth=depth, certificate=cert, replay=report)
    if detail:
        info.update(table=table, names=names, plan=asdict(plan))
    return info


def benchmarks(loan):
    rows, totals = [], Counter()
    for m in (4, 6, 8, 10, 12, 16, 20, 24, 32, 64):
        # Try the smallest d with 4^d >= m. Each observer has d
        # post-screening copies when f = d-1.
        small = ((m-1).bit_length()-1)//2
        cases = [(m, alternate(m))]
        if m % 4 == 0 and m > 4:
            cases.append((4, joined(m, 4)))
        for width, line in cases:
            check(all(abs(i-j) != 1 for i, j in zip(line, line[1:])), "Shared edge")
            for f in sorted({small, (m//2-1).bit_length()}):
                # A matched one- and two-fault comparison at m=8.
                seed = SEED+10000*m+10*width+f
                row = trial(loan, totals, panel(line), f, seed, 2+m//width,
                            full=(m <= 8 or (m <= 16 and f <= 1)),
                            compare=m <= 8 or (width == m and f == 1 and m <= 16),
                            detail=(m == 8 and f == 1))
                rows.append(dict(block=width, **row))
        print("panels", m, dict(totals), flush=True)
    return dict(totals=dict(totals), rows=rows)


def restrictions(loan):
    totals, rows = Counter(), []
    for m in (4, 6, 8, 12, 16, 24, 64):
        f = (m//2-1).bit_length()
        full = (1 << m)-1
        masks = (range(1, full) if m <= 8 else
                 sorted({full ^ (1 << j) for j in (0, 1, m//2, m-2, m-1)}))
        digest = sha256()
        for k, mask in enumerate(masks):
            row = trial(loan, totals, panel(alternate(m), mask), f,
                        SEED+2000000+1000*m+k, 2, full=(m <= 4 or mask.bit_count() <= 2))
            digest.update(bytes.fromhex(row["replay"]["digest"]))
        rows.append(dict(m=m, subsets=len(masks), f=f, digest=digest.hexdigest()))
        print("proper", m, dict(totals), flush=True)
    return dict(totals=dict(totals), rows=rows)


def capacity(loan):
    # Retrospective diagnostic. Give every possible singleton deletion
    # the same two-copy remainder at each observer.
    rows = []
    for m in (4, 6, 8, 10, 12, 14, 16, 18):
        table = loan.carry(panel(alternate(m)))
        works = []
        for i in range(2, m+2):
            low = [j for j in range(2, m+2) if j != i]
            if channel_tree(table, [0, 1], low, 2) is not None:
                works.append(i-1)
        rows.append(dict(m=m, fits=works))
    check(rows[4]["fits"] == [1, 3, 4, 5, 6, 7, 8, 9, 10, 12], "Twelve-target tie")
    table, names = anonymous(panel(alternate(12)), Random(SEED+1), loan)
    plan, cert = buy(table, 1, loan)
    check(plan and cert["attempts"] > 1, "Unexercised retry")
    depth = verify(table, plan, cert)
    record = replay(table, plan, respond)
    check(sum(plan.stock) == 45, "Recovered stock")
    failed = [i for i in range(2, 14) if names[i] != cert["greedy"][0]]
    check(channel_tree(table, [plan.first, plan.second], [names[i] for i in failed], 2)
          is None, "Greedy control succeeded")
    return dict(rows=rows, names=names, certificate=cert, depth=depth, copies=sum(plan.stock),
                replay=record, first=names.index(cert["greedy"][0])-1,
                final=names.index(cert["excluded"][0])-1)


def negatives(loan):
    rejected = []
    for j in range(3):
        table = panel(alternate(6))
        if j == 0:
            table[0][1] = 4
        elif j == 1:
            # Join the first and final vertices to close a cycle.
            table[0][-1] = 4 | (4 << 5)
        else:
            # Add a third neighbor at an interior vertex.
            table[0][-1] |= table[0][3]
        try:
            buy(table, 2, loan)
        except ValueError as err:
            rejected.append(str(err))
    check(rejected == ["Reciprocal support", "Cycle in a row", "Branch in a row"],
          ("Detector controls", rejected))
    narrow, _ = buy(loan.carry(panel(alternate(8))), 0, loan)
    check(narrow is None, "Too many for two binary questions")
    return rejected


def evaluate():
    pin, loan = sources(), Loan(SEED)
    result = dict(sources=pin, rejected=negatives(loan), capacity=capacity(loan))
    result["benchmarks"] = benchmarks(loan)
    result["restrictions"] = restrictions(loan)
    result["orders"] = scan()
    result["receipt"] = loan.receipt()
    check(pin == sources(), "Inputs changed")
    return result


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"results.json"), options.write)
