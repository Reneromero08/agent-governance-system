"""Test single-bit calibration decisions selected before depth lookup.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B relay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

from blind import cardinal, design, possibilities, question, unresolved
from deeper import HERE
from panels import Bench, bench, pop
from rejections import demand
from relay_world import build, instrument, observe, price


def sources():
    names = ("ONE_BIT.md", "blind.py", "relay_world.py", "relay.py", "holdout.json",
             "panels.py", "deeper.py", "policies.rs", "rejections.py", "solver.py",
             "partitions.py", "../task_equivalence/apparatus_tasks.py")
    return {k: sha256((HERE/k).read_bytes()).hexdigest() for k in names}


def digest(obj):
    return sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def trial(h, rig):
    catalog, sizes = design(h)
    methods = ("maximum", "subset") if h == 6 else ("subset",)
    domain = sum(cardinal(n, h) for n in range(1, 26))
    demand(domain == {6: 111460, 7: 1066819}[h], "Bad domain")
    counts = {name: Counter() for name in methods}
    j, controls = 0, 0
    for group, questions in catalog:
        pairs = tuple(combinations(range(len(group)), 2))
        for k, t in enumerate(group):
            j += 1
            matrix = rig.store(instrument(t, 8700000+h*10000+j))
            cards, seen, freq = observe(matrix)
            demand((cards, seen) == possibilities(t), "Misclassified observer or token")
            controls += sum(freq.values())
            for name, (q, _) in zip(methods, questions, strict=True):
                if q is None:
                    continue
                src, dst, yes, predictions = q
                result = {v in yes for v in seen[src, dst]}
                demand(sum(1 << b for b in result) == predictions[k], "Unexpected relay")
                counts[name].update(probed_shapes=1, choices=freq[src, dst],
                                    uncertain_answers=int(len(result) > 1))
        for name, (q, left) in zip(methods, questions, strict=True):
            if q:
                actual = tuple((a, b) for a, b in pairs if q[-1][a] & q[-1][b])
                demand(actual == left, "Incorrect residue")
            else:
                demand(pairs == left, "Name leak")
            counts[name].update(probed_groups=int(q is not None), residual_pairs=len(left),
                                residual_groups=int(bool(left)), pairs=len(pairs))
    demand(j == sum(sizes.values()), "Missing calibration")
    record = dict(domain=domain, ambiguous_by_n=sizes, ambiguous_groups=len(catalog),
                  ambiguous_shapes=j, all_choices=controls, methods=counts,
                  plan_sha256=digest(catalog))
    print("Designed", h, record, flush=True)
    return catalog, record


def conflicts(catalog, index, prices):
    return sorted((a, b) for a, b in unresolved(catalog, index) if prices[a] != prices[b])


def evaluate():
    inputs = sources()
    rig = Bench(8770000)
    smaller, six = trial(6, rig)
    larger, seven = trial(7, rig)
    # Depths first enter here. Only unresolved pairs require a price comparison.
    old = json.loads((HERE/"holdout.json").read_bytes())["depths"]
    needed = {t for edge in unresolved(larger) for t in edge}
    demand(all(t in old for group, _ in smaller for t in group), "Missing old cost")
    binary, rust = build()
    primary = price(binary, needed-old.keys(), rig, 9000000)
    prices = {**old, **primary["depths"]}
    failed = {}
    for tag, deck, index in (("six_max", smaller, 0), ("six_any", smaller, 1),
                             ("seven_any", larger, 0)):
        failed[tag] = conflicts(deck, index, prices)
    # For a failed group identify whether the choice of question matters.
    failed_nodes = {x for pairs in failed.values() for edge in pairs for x in edge}
    review = {g for deck in (larger, smaller) for g, _ in deck if failed_nodes.intersection(g)}
    extra = {x for g in review for x in g}-prices.keys()
    secondary = price(binary, extra, rig, 10000000)
    prices.update(secondary["depths"])
    diagnostic = []
    for group in sorted(review):
        relevant = tuple((i, j) for i, j in combinations(range(len(group)), 2)
                         if prices[group[i]] != prices[group[j]])
        q, left = question(group, relevant=relevant)
        diagnostic.append(dict(group=group, costs=[prices[t] for t in group],
                               oracle=q, unsplit=len(left)))
    # Give one concrete reference case with every answer checked on the new relabeling.
    x = json.loads((HERE/"holdout.json").read_bytes())["shared"]["example"]["x"]
    g, qs = next((g, qs) for g, qs in smaller if x in g)
    sample = dict(group=g, depths=[old[t] for t in g], maximum=qs[0][0], subset=qs[1][0])
    print("Mixed pairs", {tag: len(v) for tag, v in failed.items()},
          "unsolved groups", sum(bool(r["unsplit"]) for r in diagnostic), flush=True)
    demand(inputs == sources(), "Changed inputs")
    return dict(sources=inputs, six=six, seven=seven, example=sample,
                checked_residual_shapes=len(needed), reused=len(needed & old.keys()),
                solver_sha256=rust, primary=primary, secondary=secondary,
                mixed=failed, diagnostic=diagnostic, tape=pop.receipt(rig.tape))


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"relay.json"), opts.write)
