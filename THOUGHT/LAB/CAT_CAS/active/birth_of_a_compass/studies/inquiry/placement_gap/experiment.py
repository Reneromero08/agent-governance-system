"""Check individual, shared-stock and common-controller prices independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish knowing the price from knowing where to pay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json

from placed import (HERE, SYMBOLS, Ledger, Loan, arbitrary, baseline, bench, check,
                    common, construct, fixture, order, physical, repeat, replace,
                    sample, solve, witness)
from corroborate import cost, merge, supports
from direct import direct

SEED = 12201619
SIZES = (4, 6, 8, 10, 12, 16, 32, 62)


def sources():
    paths = ("PROTOCOL.md", "placed.py", "experiment.py", "../blind_supports/evidence.py",
             "../blind_supports/corroborate.py", "../blind_supports/controls.py",
             "../blind_supports/proof.json", "../blind_supports/ordering.json",
             "../two_paths/cover.py", "../two_paths/witness.py",
             "../ambiguous_peers/direct.py", "../ambiguous_peers/resolve.py")
    return {path: sha256((HERE/path).read_bytes()).hexdigest() for path in paths}


def update(digest, record):
    digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii"))
    digest.update(b"\n")


def alternatives(ledger):
    """Score every support in each cell, then spend the global budget once."""
    masks = supports(SYMBOLS)
    full = ((1 << SYMBOLS)-1) << 2
    table = baseline(ledger)
    changes = []
    for (p, i), counts in ledger.cells.items():
        scored = [(s, cost(counts, s)) for s in masks]
        check([s for s, c in scored if c == 0] == [table[p][i]], "Clean support")
        perturbed = [s for s, c in scored if c == 1]
        check(merge([table[p][i], *perturbed], full) == ledger.envelope[p, i], "Envelope")
        if perturbed:
            check(p == 1 and len(perturbed) == SYMBOLS-1, "Unresolved cell")
            changes.extend((i, s) for s in perturbed)
    check(len(changes) == (SYMBOLS-1)*(len(ledger.peers)-2), "Incomplete worlds")
    return changes


def compare(table, plan, loan, seed):
    """Independent general optimizer on small examples, then physical replay."""
    m, f = len(table)-2, plan.f
    price = sum(plan.stock)
    record = dict(copies=price)
    if m <= 8:
        expected, stats = solve(table, f, loan)
        check(sum(expected.stock) == price, "Optimizer disagreement")
        record.update(optimizer=dict(stats), exhaustive=physical(table, plan))
    else:
        record.update(sampled=sample(table, plan, seed))
    if m == 4:
        other = direct(table, f)
        check(other["minimum"] == price, "Physical minimax disagreement")
        record.update(direct=other)
    return record


def individuals(ledger, f, loan, seed):
    m = len(ledger.peers)
    line, clean = order(ledger), baseline(ledger)
    changes = alternatives(ledger)
    change_set = set(changes)
    edges = [witness(ledger, list(e)) for e in zip(line, line[1:])]
    check(set(edges) <= change_set, "A witnessed world is missing")
    # Two different edges may legitimately use the same alternative.
    choices = {None: "clean", edges[0]: "neighbor",
               next(pair for pair in changes if pair[1].bit_count() == 1): "singleton"}
    digest, examples = sha256(), {}
    prices, depths = set(), Counter()
    for change in [None, *changes]:
        i, table = (line[0], clean) if change is None else (
            change[0], replace(clean, *change))
        plan, depth = construct(table, f, line, [i], [line], loan)
        depths[depth] += 1
        prices.add(sum(plan.stock))
        update(digest, [change, asdict(plan)])
        if change in choices:
            examples[choices[change]] = compare(table, plan, loan, seed+len(examples))
    check(prices == {(m+2)*(2*f+1)+3}, "Variable individual price")
    return dict(worlds=1+len(changes), copies=prices.pop(), edges=len(edges),
                singleton_changes=sum(s.bit_count() == 1 for i, s in changes),
                depths=sorted(depths.items()), examples=examples, digest=digest.hexdigest())


def curve(ledger, f, loan, seed):
    line = order(ledger)
    m = len(line)
    rows = []
    for r, name in enumerate([None, *reversed(line[1:-1])]):
        if name is not None:
            repeat(ledger, name, loan)
        u = len(ledger.unresolved(1))
        plan, proof = common(ledger, f, loan)
        other, cert = arbitrary(ledger, f, loan)
        check(u == m-2-r and len(ledger.calls) == 7*m+2+r, "Confirmation count")
        h = m//2-(r+1)//2
        price = (m+2)*(2*f+1)+2+h
        check(sum(plan.stock) == sum(other.stock) == price, "Shared price")
        check(len(proof["paid"]) == h == len(cert["paid"]), "Lower witness")
        rec = compare(ledger.table(1), plan, loan, seed+r)
        rec.update(r=r, u=u, h=h, worlds=1+(SYMBOLS-1)*u, depth=proof["depth"])
        if r == 0 or (u == 1 and m in (8, 62)):
            rec.update(witness=proof, purchase=asdict(plan))
        rows.append(rec)
    return rows


def masks(ledger, f, loan):
    line = order(ledger)
    m = len(line)
    digest, rows = sha256(), []
    for r in range(m-1):
        counts, examples = Counter(), {}
        for chosen in combinations(line[1:-1], r):
            state = Ledger(m, 1)
            for call in ledger.calls:
                state.add(*call)
            for i in chosen:
                repeat(state, i, loan)
            plan, proof = arbitrary(state, f, loan)
            h = len(proof["paid"])
            counts[h] += 1
            examples.setdefault(h, [line.index(i)+1 for i in chosen])
            update(digest, [chosen, proof, asdict(plan)])
        u = m-2-r
        check(min(counts) == 1+u//2, "Best placement")
        check(max(counts) == max(1, min(m//2, u)), "Worst placement")
        rows.append(dict(r=r, counts=sorted(counts.items()), best=examples[min(counts)],
                         worst=examples[max(counts)], size=sum(counts.values())))
    check(sum(row["size"] for row in rows) == 1 << (m-2), "Missing mask")
    return dict(rows=rows, digest=digest.hexdigest())


def evaluate():
    pin = sources()
    loan, panels = Loan(SEED), []
    totals = Counter()
    for m in SIZES:
        seed, f = SEED+1000*m, (m//2-1).bit_length()
        ledger = fixture(m, seed, loan)
        item = dict(m=m, seed=seed, f=f, length=len(ledger.calls), path=order(ledger))
        item["individual"] = individuals(ledger, f, loan, seed+200)
        if m <= 12:
            item["masks"] = masks(ledger, f, loan)
            totals["masks"] += sum(row["size"] for row in item["masks"]["rows"])
        item["curve"] = curve(ledger, f, loan, seed)
        totals.update(worlds=item["individual"]["worlds"], prices=len(item["curve"]),
                      edges=item["individual"]["edges"])
        for row in [*item["individual"]["examples"].values(), *item["curve"]]:
            totals["optimizer"] += int("optimizer" in row)
            totals["direct"] += int("direct" in row)
            totals["exhaustive"] += row.get("exhaustive", {}).get("cases", 0)
            totals["sampled"] += row.get("sampled", {}).get("assignments", 0)
        panels.append(item)
        print("targets", m, "cumulative", dict(totals), flush=True)
    check(pin == sources(), "Changed inputs")
    return dict(seed=SEED, sources=pin, panels=panels, totals=dict(totals),
                receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"results.json"), options.write)
