"""Test the anonymous planner on exact trees, renamings, and independent small games.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from random import Random

from capacity import check, design, discover
from shells import (HERE, Loan, all_small, anonymous, bench, community, crosses,
                    partitions, tree, witness_library)
from small_game import independent
from validation import certify, replay

SEED = 12171800
PHYSICAL = ((1, 4), (2, 5), (3, 6))


def sources():
    names = ("PROTOCOL.md", "capacity.py", "shells.py", "small_game.py", "validation.py",
             "experiment.py", "../arbitrary_pairs/proof.json", "../collective_obstruction/octets.py",
             "../task_equivalence/apparatus_tasks.py", "../blind_refinement/population.py",
             "../selective_resolution/run.py")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in names}


def negative(panel, plan):
    """Break uniformity of a group while preserving its possible letters."""
    q = plan.q
    peer = next(i for i in range(len(panel)) if i != q)
    mask = panel[q][peer]
    # Just one of the peer's two possible signals is corrupted.
    changed = replace(plan, tests=(plan.tests[0] ^ (mask & -mask),) + plan.tests[1:])
    try:
        certify(panel, changed, 3)
    except ValueError as error:
        check(str(error) == "Pivot leaks the wiring", "Unrelated rejection")
        return str(error)
    raise ValueError("Corrupt question accepted")


def run_case(raw, t, accepted, seed, loan, totals, concrete=-1, feature=False):
    cases = []
    for j in (0, 1):
        panel, secret = anonymous(raw, Random(seed+109*j), loan)
        found = discover(panel)
        check((found is not None) == accepted, ("Scope mismatch", seed, t))
        if found is None:
            check(design(panel, 0) is None, "Quoted unsupported input")
            totals["refusals"] += 1
            continue
        q, groups = found
        check(len(groups) == t and (t == 1 or q == secret[0]), "Wrong discovery")
        totals["recognized"] += 1
        case = dict(pivot=q, sizes=sorted(map(len, groups)), prices=[], widths=[])
        for f in range(4):
            plan = loan.policy(design(panel, f))
            check(plan.q == q, "Different observer")
            totals.update(certify(panel, plan, t))
            totals["policies"] += 1
            cost = sum(plan.stock)
            case["prices"].append(cost)
            case["widths"].append(plan.stock[q])
            padding = case["prices"][0]+2*f*len(panel)-cost
            check(0 <= padding <= 2*f, "Impossible saving")
            if padding:
                totals["better_than_padding"] += 1
            if f <= concrete:
                play = replay(panel, plan)
                totals["assignments"] += play["assignments"]
                case.setdefault("play", []).append(play)
            if feature and f == 1:
                case["control"] = negative(panel, plan)
                case["policy"] = asdict(plan)
                case["row"] = panel[q]
        cases.append(case)
    if cases:
        check(all(cases[0][k] == cases[1][k] for k in ("sizes", "prices", "widths")),
              "Name dependence")
    return cases


def hierarchy(loan):
    totals, data, rng = Counter(), {}, Random(SEED+2)
    example = None
    for h in range(2, 9):
        panel = list(partitions(h))
        check(len(set(panel)) == len(panel) == (2, 5, 15, 52, 203, 877, 4140)[h-2],
              "Partition count")
        if h > 6:
            strata = [[p for p in panel if len(p) == k and crosses(p)] for k in range(1, h//2+1)]
            strata.append([p for p in panel if not crosses(p)])
            panel = [p for pool in strata for p in rng.sample(pool, min(8, len(pool)))]
        hits = Counter()
        checks = 0
        for i, parts in enumerate(panel):
            if h <= 3:
                checks += all_small(parts)
            feature = parts == PHYSICAL
            trials = run_case(tree(parts), len(parts), crosses(parts),
                              SEED+100000*h+300*i, loan, totals,
                              concrete=1 if feature else -1, feature=feature)
            if trials:
                hits[len(parts)] += 1
            if feature:
                example = trials
        data[h] = dict(tested=len(panel), recognized=dict(hits), brute=checks,
                       refused=len(panel)-sum(hits.values()),
                       named_parts=panel if h > 6 else "all")
        print("height", h, "tested", len(panel), "recognized", hits, flush=True)
    check(example and example[0]["prices"][:2] == [126, 253], "Prediction failed")
    return dict(heights=data, example=example, totals=dict(totals))


def stress(loan):
    totals, data = Counter(), {}
    for t in range(1, 25):
        trials = run_case(community(t), t, True, SEED+800*t, loan, totals)
        run_case(community(t, broken=True), t, False, SEED+800*t+300, loan, totals)
        item = trials[0]
        data[t] = dict(prices=item["prices"], widths=item["widths"],
                       saved=[2*f+item["widths"][0]-c for f, c in enumerate(item["widths"])])
    raw = [[3 if i == p else 4 if p else 2 << i for i in range(4)] for p in range(4)]
    brute = run_case(raw, 3, True, SEED+1, loan, totals, concrete=3)
    return dict(community=data, compact=brute, totals=dict(totals))


def evaluate():
    pinned = sources()
    loan = Loan(SEED)
    charts = witness_library(loan)
    panels = hierarchy(loan)
    print("trees", panels["totals"], flush=True)
    synthetic = stress(loan)
    print("stress", synthetic["totals"], flush=True)
    games = independent()
    check(pinned == sources(), "Input changed during sweep")
    return dict(sources=pinned, charts=charts, trees=panels, stress=synthetic,
                games=games, receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"results.json"), options.write)
    print(report["receipt"])
