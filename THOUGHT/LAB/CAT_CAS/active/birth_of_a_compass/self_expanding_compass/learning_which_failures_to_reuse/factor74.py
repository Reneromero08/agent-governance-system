"""Retrospective construction for Reader 74. No whole-plan search or refitting.

FRAME: bridge
CONSTRUCTION INPUTS: public row family, covariant ternary table and optional forbidden site triples
VERIFICATION INPUTS: pinned panel hashes, affine responses, drift and every single output substitution
CARRIER: catalytic_tape
REPRO: python -B factor74.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate phase recovery from local distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: retrospective finite code construction, no learning or new register writes
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
import json
import numpy as np

from panel74 import HERE, SEED, draw, stamp
from audit73 import PARENT, absolute, compare
from grade72 import histories


def sees_edges(task, motifs, order):
    """Only comparisons that change exactly one of these three inputs matter."""
    q = task["q"]
    i, j, k = order
    projected = {(x[i], x[j], x[k]) for x in motifs}
    values = {(a,b,c): task["t"][(a*q+b)*q+c] for a,b,c in projected}
    return all(values[x] != values[y] for x,y in combinations(projected, 2)
               if sum(a != b for a,b in zip(x,y)) == 1)


def design(task, forbidden=None):
    # Each public orbit lists its zero-background motif first.
    motifs = task["x"][::task["q"]]
    live = [i for i in range(8) if any(x[i] for x in motifs)]
    fixed = [i for i in range(8) if i not in live]
    assert len(live) in (3, 4)
    if forbidden is None:
        # Four data positions, padding with a fixed site if needed.
        data = live + fixed[:4-len(live)]
        anchors = fixed[-4:]
        forbidden = set()
    else:
        # With three variables each pair may take a different fixed pad.
        data, anchors = live, fixed
    ref = [[1,*s] for s in combinations(anchors, 3) if s not in forbidden][:3]
    ordinary = []
    tests = 0
    for omit in data:
        rest = [i for i in data if i != omit]
        for padding in combinations(anchors, 3-len(rest)):
            support = tuple(rest)+padding
            if tuple(sorted(support)) in forbidden:
                continue
            for order in permutations(support):
                tests += 1
                if sees_edges(task, motifs, order):
                    ordinary.append([0,*order])
                    break
            else:
                continue
            break
        if len(ordinary) == 3:
            break
    if len(ref) != 3 or len(ordinary) != 3:
        return None, tests
    plan = ref+ordinary
    assert all(tuple(sorted(w[1:])) not in forbidden for w in plan)
    return plan, tests


def reduced_distance(task, plan):
    """Exact minimum for the separated design, with an injective phase table."""
    q = task["q"]
    local = []
    for x in task["x"][::q]:
        assert all(x[i] == x[j] == x[k] == 0 for _,i,j,k in plan[:3])
        local.append(x + [task["t"][(x[i]*q+x[j])*q+x[k]] for _,i,j,k in plan[3:]])
    return min([3] + [sum(i != j for i,j in zip(a,b)) for a,b in combinations(local, 2)])


def grade(world, plan):
    q = world["task"]["q"]
    assert reduced_distance(world["task"], plan) == 3
    # Rebuild absolute words with original T, intercepts and rates.
    words = list(absolute(dict(world, bank=plan, fallback=[]), tuple(range(q)), range(6)))
    assert not compare(words)
    ok, events = histories(np.array([list(w) for w in words], dtype=np.int64), q)
    assert ok == 1
    return Counter(panels=1, worlds=len(words), histories=events)


def run():
    raw = (HERE/"choices74.holo").read_bytes()
    assert sha256(raw).hexdigest() == "0a951a6c13e1ed5172e53ee0decd07e623f64d8360e9268fb97671fb10c4a6e9"
    cases = json.loads(raw)["geometry"]["coordinates"]["rows"]
    assert len({tuple(c["key"]) for c in cases}) == len(cases) == 192
    all_plans = Counter()
    fresh = Counter()
    controls = Counter()
    examples = {}
    for case in cases:
        key = tuple(case["key"])
        w = draw(*key, SEED, PARENT)
        assert stamp(w) == case["public"]
        task = w["task"]
        q = task["q"]
        _, g, z = w["device"]
        assert all(len({(u+r*v)%q for u,v in zip(z,g)}) == q for r in range(q))
        assert task["t"][0] == 0
        assert all([(v+h)%q for v in row] == task["x"][n*q+h]
                   for n,row in enumerate(task["x"][::q]) for h in range(q))
        # Covariance follows from this one-step identity on the cyclic clock.
        ternary = np.asarray(task["t"]).reshape(q,q,q)
        assert np.array_equal(np.roll(ternary, -1, axis=(0,1,2)), (ternary+1)%q)
        main, count = design(task)
        assert main and count <= 24
        controls["local_orders"] += count
        controls["most_orders"] = max(controls["most_orders"], count)
        controls["no_reordering"] += int(count == 3)
        # Same four data sites, omit the first three in order, no orientation tests.
        variable = sorted({k for x in task["x"][::q] for k,v in enumerate(x) if v})
        fixed = sorted(set(range(8))-set(variable))
        data = variable + fixed[:4-len(variable)]
        plain = main[:3]+[[0,*(j for j in data if j != i)] for i in data[:3]]
        controls["fixed_order_ok"] += int(reduced_distance(task, plain) == 3)
        score = grade(w, main)
        all_plans.update(score)
        # This ternary is covariant and idempotent, but misses two inputs.
        projection = dict(task, t=[i for i in range(q) for _ in range(q*q)])
        assert design(projection)[0] is None
        used = {tuple(sorted(c[1:])) for c in w["bank"]}
        alt, _ = design(task, used)
        if alt:
            fresh.update(score if alt == main else grade(w, alt))
            examples[key] = alt
        else:
            controls["fresh_declines_"+key[1]] += 1

    # Only after both constructions, identify the cases previously blocked.
    src = (HERE/"min74.json").read_bytes()
    assert sha256(src).hexdigest() == "9e32a12cb41173a54881c2ef9eca31208b7b5e38bca14b68277675746bd49f3b"
    blocked = [tuple(r["key"]) for r in json.loads(src)["rows"] if r["best"] is None]
    print("free supports", dict(all_plans))
    print("fresh supports", dict(fresh))
    print("controls", dict(controls))
    assert len(blocked) == 3
    for key in blocked:
        print("formerly fixed types", key, "fresh 3+3", examples[key])


if __name__ == "__main__":
    run()
