"""Distinguish existence of a discount, an optimal choice and the full wiring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tasks247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from itertools import combinations

from blind247 import discover
from bound235 import pins, load
from learn246 import projected
from learn247 import sample, sockets, WIDTH
from peel227 import digest, encoded, need, mode, save
from rewire247 import WIRING, compile_audit


def split(answers, site, universe):
    """Group tests on one row. Each possible answer is a unique minimum."""
    if len(answers) == 1:
        return {"answer": answers[0]}
    options = []
    for anchor in sorted({a for a, _ in answers if a}):
        addresses = sorted(s for a, s in answers if a == anchor)
        for k in range(1, len(addresses)+1):
            mask = anchor | sum(addresses[:k])
            if k < len(answers):
                options.append((max(k, len(answers)-k), k, mask))
    _, _, m = min(options)
    yes = [a for a in answers if a[0] == m & universe and m & a[1]]
    no = [a for a in answers if a not in yes]
    return dict(ask=(site, m), yes=split(yes, site, universe), no=split(no, site, universe))


def ask_tree(tree, oracle):
    log = []
    while "ask" in tree:
        i, m = tree["ask"]
        result = oracle(i, m)
        log.append((i, m))
        tree = tree["yes" if result else "no"]
    return tree["answer"], log


def run():
    d = load(WIRING)
    truth, layout, _, _ = sample()
    buttons = sockets(layout)[:3]
    initial = [r[0] for r in truth]
    old = discover(WIDTH, initial, lambda i, m: truth[i][projected(m, buttons)])
    laws, tree, _ = compile_audit(WIDTH, initial, old["actions"], old["trace"])
    need(digest(encoded(tree)) == digest(encoded(d["tree"])), "Different acquisition")
    domain = sum(1 << k for k in old["actions"])
    sub = [m for m in range(1 << WIDTH) if m & domain == m]
    paid = {(i, m): bool(y) for i, m, y in old["trace"]}
    paid.update({(i, 0): y for i, y in enumerate(initial)})
    # Select a challenge using observed answers, before any extra question.
    site = next(i for i, v in enumerate(initial) if not v and
                all(paid[i, m] == (m == domain) for m in sub))
    shortcuts = sorted({(c[0], c[1]) for c in laws if c and c[2] == domain})
    anchors = sorted({a for a, _ in shortcuts})
    alternatives = [(0, 0), *shortcuts]
    remedy = split(alternatives, site, domain)
    alarm = {"answer": False}
    for a in reversed(anchors):
        m = a | sum(s for b, s in shortcuts if a == b)
        alarm = dict(ask=(site, m), yes={"answer": True}, no=alarm)
    costs = {"alert": Counter(), "action": Counter()}
    leaves = set()
    for mapping in d["wiring"]:
        def physical(mask):
            base = projected(mask, buttons)
            if mapping is not None:
                trigger, spare, target = mapping
                if base == trigger and mask & (1 << spare):
                    return target
            return base

        def query(i, m):
            need(i == site and (i, m) not in paid, "Repeated observation")
            return truth[i][physical(m)]

        # Exhaust all singleton and pair requests independently of the tree.
        cheap = [sum(1 << k for k in combo) for n in (1, 2)
                 for combo in combinations(range(WIDTH), n)
                 if truth[site][physical(sum(1 << k for k in combo))]]
        need(len(cheap) <= 1 and truth[site][physical(domain)], "No unique optimum")
        flag, path = ask_tree(alarm, query)
        action, road = ask_tree(remedy, query)
        need(flag == bool(cheap) and sum(action) == (cheap[0] if cheap else 0), "Wrong decision")
        costs["alert"][len(path)] += 1
        costs["action"][len(road)] += 1
        leaves.add(cheap[0] if cheap else domain)

    # Whatever row we choose, a query can activate only one singleton
    # footprint. To disprove all discounts on the clean branch requires
    # one test for each anchor with a still possible discount.
    need(len(leaves) == len(alternatives) and len(anchors) == max(costs["alert"]), "Alert bound")
    need((len(leaves)-1).bit_length() == max(costs["action"]), "Action bound")
    result = dict(row=site, classes=len(leaves), anchors=anchors, costs={k:dict(v) for k,v in costs.items()},
                  depths=[max(costs["alert"]), max(costs["action"]), d["worst"]])
    print(result)
    return dict(inputs=pins(WIRING, "rewire247.py", "tasks247.py"),
                alarm=alarm, remedy=remedy, **result)


if __name__ == "__main__":
    write = mode()
    save("tasks247.json", encoded(run()), write)
