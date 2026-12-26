"""Challenge the placement rule on all 105 tasks with 49 distinct commands and two extra copies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from hashlib import sha256
import json

from discovery import learn
from quotient import compile_nine
from retarget import route, shorten
from route_audit import audit_tree
from selection import compile_plan
from routing import replay, score
from apparatus_tasks import require


def projector(column, other):
    """Direct inner product on partition matrices, independent of the joint histogram."""
    sizes, lengths = Counter(column), Counter(other)
    total = Fraction()
    for a, b in zip(column, other):
        for c, d in zip(column, other):
            if a == c and b == d:
                total += Fraction(1, sizes[a]*lengths[b])
    require(total.denominator == 1, "Nonintegral overlap")
    return int(total)


def challenge(rig, g, chart, trees, base):
    columns = list(zip(*g.symbols))
    lone, = (p for p, column in enumerate(columns) if len(set(column)) == 6)
    groups = sorted(block.families for block in g.blocks if len(block.families) == 2)
    relative = {p: projector(columns[p], columns[lone]) for p, _ in groups}
    totals, cases, samples, mutual = Counter(), [], {}, {}
    for j, hard in enumerate(combinations(groups, 2)):
        # Distinct singleton menus except one cross-family tie in every soft group.
        commands = list(range(62))
        for a, b in groups:
            if (a, b) not in hard:
                commands[g.pairs[b][0]] = g.pairs[a][0]
        require(len(set(commands)) == 49 and all(commands[x] != commands[y] for x, y in g.pairs),
                "Malformed adversarial task")
        yes, training, _, _ = learn(g, 64, lambda x, action: int(commands[x] == action))
        plan = compile_plan(g, yes)
        p, q = sorted(plan.additions)
        require({p, q} == {block[0] for block in hard} and training["final"] == 2, "Wrong purchase")
        pair = projector(columns[p], columns[q])
        distance = relative[p]+relative[q]
        predicted = 9 if distance <= 5 else 10
        policy = compile_nine(trees, chart, plan) if predicted == 9 else route(base, chart, plan)
        short = shorten(policy, g.symbols, yes)
        raw, = rig.store((json.dumps(short, separators=(",", ":")).encode(),))
        tree = json.loads(raw)
        audit = audit_tree(tree, g.symbols, yes, plan.additions)
        stats, paths = score(rig, tree, plan.additions, [1 << c for c in commands])
        worst = max(len(path[-1]) for path in paths)
        require(worst == predicted and stats["assignments"] == 62*96 and
                audit["settings_at_stops"] == len(paths), "Failed placement prediction")
        mutual.setdefault(pair, Counter())[worst] += 1
        totals.update(tasks=1, assignments=stats["assignments"], paths=len(paths),
                      queried=training["paid"], nine=int(worst == 9), ten=int(worst == 10))
        cases.append(dict(families=[p, q], relative=[relative[p], relative[q]], mutual=pair,
                          maximum=worst, tree_sha256=sha256(raw).hexdigest()))
        if pair == 2 and worst not in samples:
            samples[worst] = dict(families=[p, q], replay=replay(rig, tree, plan.additions,
                                                                  paths, 1000+j))
    require(totals["tasks"] == 105 and set(samples) == {9, 10}, "Missing control")
    return dict(cases=cases, samples=samples, lone=lone, relative=relative,
                by_mutual=mutual, totals=totals)
