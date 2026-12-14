"""Grade frozen adaptive policies against independent interval and gap calculations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
import json

from bound235 import pins
from grade246 import adjacency, OUT
from inspect240 import columns
from law246 import direct, join
from learn247 import LEARN, SOURCES, actual, sockets
from learn246 import projected
from peel227 import digest, encoded, lock, mode, need, save
from policy246 import POLICY
from screen242 import source, near
from train245 import CUT, public

GRADE = "grade247.json"


def loaded():
    d = json.loads(lock(LEARN))
    need(d["inputs"] == pins(*SOURCES), "Calibrator changed after freeze")
    return d


def remap(world, j):
    """Explicit wiring table, independent of the intervention simulator."""
    plain = tuple(range(8))
    swapped = (0, 4, 2, 6, 1, 5, 3, 7)
    if world == "inhibitor":
        return plain + (0, 0, 2, 2, 4, 4, 6, 6)
    routes = {"clean": plain, "swap": swapped, "crossover": swapped if j % 2 else plain,
              "priority": (0, 1, 2, 3, 4, 4, 6, 6), "interior": (0, 1, 2, 3, 4, 4, 6, 7)}
    return routes[world] * 2


def truth_table(world, j, response):
    return tuple(response[m] for m in remap(world, j))


def decide(tree, positions, row):
    queries = []
    while "ask" in tree:
        s = tree["ask"]
        need(type(s) is int and 0 < s < (1 << 14), "Bad replay request")
        queries.append(s)
        tree = tree["yes" if row[projected(s, positions)] else "no"]
    answer = tree["recommend"]
    need(answer is None or type(answer) is int and 0 <= answer < (1 << 14), "Bad answer")
    return answer, queries


def assess(tree, positions, row):
    answer, queries = decide(tree, positions, row)
    optimum = min((k.bit_count() for k, y in enumerate(row) if y), default=None)
    if answer is None:
        verdict = "unavailable" if optimum is None else "missed"
    elif not row[projected(answer, positions)]:
        verdict = "failed"
    else:
        verdict = "optimal" if answer.bit_count() == optimum else "wasteful"
    return verdict, len(queries), sum(k.bit_count() for k in queries)


def properties(row):
    flip = any(row[s] and not row[s | b] for s in range(16) for b in (1, 2, 4, 8))
    return dict(reversal=flip, x_to_xp=row[1] and not row[5],
                x_to_all=row[1] and not row[15], all_fails=not row[15],
                rescued=not row[15] and any(row), impossible=not any(row))


def panel(entries, trees, positions):
    n = sum(entries.values())
    out = dict(warnings=n)
    for flag in properties(next(iter(entries))):
        out[flag] = sum(count for r, count in entries.items() if properties(r)[flag])
    # Rows with identical response vectors follow exactly the same path.
    for name, tree in trees.items():
        totals = Counter()
        worst = 0
        for r, count in entries.items():
            status, cost, presses = assess(tree, positions, r)
            totals[status] += count
            totals["questions"] += count * cost
            totals["presses"] += count * presses
            worst = max(worst, cost)
        totals["errors"] = n - totals["optimal"] - totals["unavailable"]
        out[name] = dict(totals, worst=worst)
    return out


def profiles(data):
    """Direct cutoffs and a separately built graph must give the same replies."""
    centers = public(data)
    adj = [adjacency(data, k) for k in range(8)]
    need(adj[0] == near(data) and all(a <= adj[0] for a in adj), "Expanded error envelope")
    records = []
    for t in join(data):
        replies = direct([centers[i] for i in t])
        pairs = tuple(combinations(t, 2))
        for edges, ok in zip(adj, replies, strict=True):
            ab, ac, ad, bc, bd, cd = (p in edges for p in pairs)
            disjoint = ab and cd or ac and bd or ad and bc
            triple = ab and ac and bc or ab and ad and bd or ac and ad and cd or bc and bd and cd
            need(ok == (not (disjoint or triple)), "Interval check disagreed")
        need(not replies[0], "Bad support")
        records.append((t, replies))
    return records


def grade(data, frozen, old):
    rows = profiles(data)
    positions = sockets(frozen["layout"])
    worlds = {}
    for name, result in frozen["worlds"].items():
        for j in (0, 1):
            need(remap(name, j) == tuple(actual(name, m, j) for m in range(16)), "Wiring drift")
        groups = defaultdict(Counter)
        examples = {}
        for j, (t, base) in enumerate(rows):
            tag = "early" if t[-1] < CUT else "late" if t[0] >= CUT else "mixed"
            r = truth_table(name, j, base)
            for bucket in (tag, "all"):
                groups[bucket][r] += 1
            if name == "priority" and len({v//2 for v in t}) == 4 and tag == "late":
                for kind in ("x_to_xp", "rescued", "impossible"):
                    if properties(r)[kind]:
                        examples.setdefault(kind, dict(signed=t, levels=[v//2 for v in t], replies=r[:8]))
        trees = {"old": old, "new": result["tree"]}
        panels = {k: panel(group, trees, positions) for k, group in groups.items()}
        worlds[name] = dict(panels=panels, examples=examples)
        d = panels["all"]
        print(name, "reversals", d["reversal"], "rescued", d["rescued"],
              "unavailable", d["impossible"], "errors", d["old"]["errors"], d["new"]["errors"],
              "late", panels["late"]["new"]["errors"], "max replies", d["new"]["worst"], flush=True)
    return dict(worlds=worlds, records_sha256=digest(encoded(rows)), evaluated=len(rows),
                signed_quartets=comb(len(data[2]), 4), clean_baselines=comb(len(data[2]), 4)-len(rows))


def run():
    frozen = loaded()
    prior = json.loads(lock(OUT))
    policy = json.loads(lock(POLICY))
    need(pins(*policy["inputs"]) == policy["inputs"] and pins(*prior["inputs"]) == prior["inputs"],
         "Prior evidence changed")
    original = policy["models"]["14"]["cheapest"]["tree"]
    gas, _ = source("mixed")
    tags = {}
    for tag in ("nominal", "stress"):
        print(tag)
        d = grade(columns(gas, (7,), tag == "stress"), frozen, original)
        before = prior["tags"][tag]
        for k, s in d["worlds"]["clean"]["panels"].items():
            need(s["warnings"] == before["interventions"]["results"][k]["warnings"], "Support shifted")
        need(d["signed_quartets"] == before["cost"]["all"]["total"], "Panel size changed")
        tags[tag] = d
    return dict(inputs=pins(LEARN, "grade247.py", "law246.py", "grade246.py", POLICY, OUT,
                            "screen242.py", "inspect240.py", "gas242.json", "companion242.json"),
                tags=tags)


if __name__ == "__main__":
    write = mode()
    save(GRADE, encoded(run()), write)
