"""Send a truthful location message and verify purchases on its exact envelope.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price a truthful message before a shared Compass purchase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication on a finite calibration family
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from copy import copy
from dataclasses import asdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"placement_gap"))
from placed import (Loan, SYMBOLS, arbitrary, baseline, bench, check, fixture, order,
                    physical, replace, sample)
from corroborate import merge

previous = run_path(str(HERE.parent/'placement_gap'/'experiment.py'))
alternatives, update = previous['alternatives'], previous['update']


def sources():
    names = ("PROTOCOL.md", "experiment.py", "../placement_gap/placed.py",
             "../placement_gap/experiment.py", "../placement_gap/results.json",
             "../placement_gap/proof.json")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def menus(line, size):
    """The public codebooks have the same group sizes, even with a remainder."""
    sites = line[1:-1]
    interleaved = [sites[j::size] for j in range(size)]
    consecutive, cursor = [], 0
    for group in interleaved:
        consecutive.append(sites[cursor:cursor+len(group)])
        cursor += len(group)
    return {"near": consecutive, "stride": interleaved}


def envelope(ledger, clean, group, includes_clean):
    """Buyer inputs are public apart from the decoded group and clean flag."""
    full = (4 << SYMBOLS)-4
    state = copy(ledger)
    state.envelope = ledger.envelope.copy()
    for i in ledger.unresolved(1):
        support = clean[1][i]
        parity = state.envelope[1, i][0]
        if i not in group:
            state.envelope[1, i] = support, support
        elif len(group) == 1 and not includes_clean:
            # This code rules out the original secondary. Every other
            # second letter and the singleton remain possible.
            state.envelope[1, i] = parity, full ^ (support ^ parity)
    return state


def representatives(ledger, line, clean, changes):
    """A single affordable counterexample forces both edges at each interior."""
    rows = {}
    for j, i in enumerate(line[1:-1], 1):
        a, b = line[j-1], line[j+1]
        opposite = ledger.envelope[1, a][0] & ledger.envelope[1, b][0]
        alt = ledger.envelope[1, i][0] | opposite
        check(opposite.bit_count() == 1 and (i, alt) in changes, "Missing hard world")
        table = replace(clean, i, alt)
        for neighbor in (a, b):
            check(all(row[i] & row[neighbor] for p, row in enumerate(table)
                      if p not in (i, neighbor)), "Missing forced pair")
        rows[i] = alt
    return rows


def optimum(m):
    """Lower bound for arbitrary codes, independent of order-based grouping.

    Enumerate all possible subsets of upgraded targets. An interior
    representative survives only if both its incident edges are hit.
    Allow one message for any subset of the worlds a stock can cover.
    """
    n = m-2
    count = 1 << n
    cost = [m+1]*count
    for stock in range(1 << m):
        mask = ((stock >> 1) | (stock & (stock >> 2))) & (count-1)
        cost[mask] = min(cost[mask], stock.bit_count())
    for j in range(n):
        for mask in range(count):
            cost[mask] = min(cost[mask], cost[mask | (1 << j)])

    @cache
    def best(mask, labels):
        if not mask or labels == 1:
            return cost[mask]
        # Break permutations of message IDs by putting the first
        # unassigned site into the next bin. Empty bins are allowed.
        head = mask & -mask
        remaining = mask ^ head
        sub, result = remaining, cost[mask]
        while True:
            first = cost[sub | head]
            if first < result:
                result = min(result, max(first, best(remaining ^ sub, labels-1)))
            if not sub:
                return result
            sub = (sub-1) & remaining

    values = [best(count-1, labels) for labels in range(1, n+1)]
    work = best.cache_info().currsize
    best.cache_clear()
    return dict(bounds=values, states=work, stocks=1 << m), cost


def campaign(panel, loan, totals):
    m, f, seed = panel["m"], panel["f"], panel["seed"]
    ledger = fixture(m, seed, loan)
    line, clean = order(ledger), baseline(ledger)
    changes = alternatives(ledger)
    n = m-2
    check(line == panel["path"] and len(changes)+1 == panel["individual"]["worlds"],
          "Original panel changed")
    representatives_by_site = representatives(ledger, line, clean, set(changes))
    digest, replays, rows = sha256(), [], []
    floor = (m+2)*(2*f+1)+2
    dp, costs = optimum(m) if m <= 12 else (None, None)
    full = (4 << SYMBOLS)-4
    lookup = {}
    for i in line[1:-1]:
        masks = [v for name, v in changes if i == name]
        lookup[i, False] = merge(masks, full)
        lookup[i, True] = merge([clean[1][i], *masks], full)

    @cache
    def purchase(group, includes_clean):
        state = envelope(ledger, clean, group, includes_clean)
        check(len(group) == len(set(group)), "Duplicate site")
        for i in line[1:-1]:
            unchanged = (clean[1][i],)*2
            reference = lookup[i, includes_clean or len(group) > 1] if i in group else unchanged
            check(reference == state.envelope[1, i], "Inexact pooled support")
        plan, proof = arbitrary(state, f, loan)
        paid = set(proof["paid"])
        check(sum(plan.stock) == floor+len(paid), "Bank")
        for i in group:
            j = line.index(i)
            check(i in paid or {line[j-1], line[j+1]} <= paid, "Missed threatened pair")
        if costs:
            mask = sum(1 << (line.index(i)-1) for i in group)
            check(costs[mask] == len(paid), "Subset oracle")
        update(digest, [group, includes_clean, proof, asdict(plan)])
        return plan

    for size in range(1, n+1):
        t = (n+size-1)//size
        row = dict(labels=size, bits=(size-1).bit_length(), max_class=t)
        for name, groups in menus(line, size).items():
            # The honest sender reports only the group. Address order
            # is public. The clean world uses group zero by convention.
            reverse = {i: j for j, group in enumerate(groups) for i in group}
            check(len(reverse) == sum(map(len, groups)) == n, "Not a partition")
            sent = [0]+[reverse[i] for i, _ in changes]
            received = loan.carry(sent)
            check(sent == received and max(received) < 1 << row["bits"], "Transport")
            counts = Counter(received)
            check(received[0] == 0 and all(i in groups[j] for (i, _), j in
                                          zip(changes, received[1:], strict=True)), "Wrong bin")
            totals["sent"] += len(received)
            prices = []
            for j, group in enumerate(groups):
                check(counts[j] == (SYMBOLS-1)*len(group)+int(j == 0), "Missing world")
                plan = purchase(tuple(group), j == 0)
                price = sum(plan.stock)
                prices.append(price)
                if size in (1, 2, n) and j == (size-1 if size == n else 0):
                    state = envelope(ledger, clean, group, j == 0)
                    record = dict(labels=size, arm=name, group=j, sites=group, price=price)
                    if m <= 6:
                        run = physical(state.table(1), plan)
                        record.update(exhaustive=run)
                        totals["exhaustive"] += run["cases"]
                    else:
                        run = sample(state.table(1), plan, seed+size)
                        record.update(sampled=run)
                        totals["sampled"] += run["assignments"]
                    replays.append(record)
            check(max(prices) == floor+(1+t//2 if name == "near" or size == 1 else t),
                  "Predicted price")
            if dp and name == "near":
                check(max(prices) == floor+dp["bounds"][size-1], "Message optimum")
            row[name] = max(prices)
            update(digest, [size, name, groups, prices])
            totals["priced_groups"] += size
        rows.append(row)
    totals.update(unique_purchases=purchase.cache_info().currsize, menus=n*2, hard_worlds=n)
    purchase.cache_clear()
    check(rows[0]["near"] == panel["curve"][0]["copies"] and
          rows[-1]["near"] == panel["individual"]["copies"], "Wrong anchors")
    wire = [rows[min(n, 1 << b)-1] for b in range((n-1).bit_length()+1)]
    check(all(r["near"] > floor+1 for r in rows[:-1]), "Premature optimum")
    return dict(m=m, f=f, seed=seed, path=line, hard=sorted(representatives_by_site.items()),
                address_bits=(n-1).bit_length(), table_bits=len(changes).bit_length(),
                digest=digest.hexdigest(), replays=replays, oracle=dp, menus=rows, wire=wire)


def evaluate():
    pin = sources()
    loan, totals = Loan(12202098), Counter()
    prior = json.loads((HERE.parent/"placement_gap"/"results.json").read_text())
    panels = []
    for panel in prior["panels"]:
        result = campaign(panel, loan, totals)
        print(panel["m"], [(r["bits"], r["near"], r["stride"]) for r in result["wire"]],
              dict(totals), flush=True)
        panels.append(result)
    check(pin == sources(), "Inputs changed")
    return dict(sources=pin, receipt=loan.receipt(), panels=panels, totals=dict(totals))


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"results.json"), options.write)
