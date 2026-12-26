"""Choose a diagonal by exact remaining mass, allowing a final batch of cells.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction

from question_plan import bits, insist


def schedules(planner, weights):
    """Optimize fixed orders, adaptive orders, and orders with a terminal batch."""
    p = planner.p
    full = p.full
    budget = planner.cost(full, 0)
    # At these two sizes all static minimizers are pure partner questions.
    sizes = Counter(d.bit_count() for d in range(full+1)
                    if d.bit_count()+planner.cells(full, d)[0] == budget)
    insist(sizes == {budget: p.r} and budget == p.r-1, "Reconsider the fixed-order class")
    unresolved = [0]*(full+1)

    @lru_cache(None)
    def optimize(known, short):
        # Return total compatible mass and (remaining weighted questions, next
        # vertex) for two different classes. Index -1 means terminate the
        # diagonal stage. A terminal batch can cost more than one question.
        if known == full:
            return weights.get(short, 0), (0, -1), (0, -1)
        mass = None
        strict = []
        mixed = []
        for i in bits(full ^ known):
            step = known | (1 << i)
            a, x, y = optimize(step, short)
            b, u, v = optimize(step, short | (1 << i))
            insist(mass is None or a+b == mass, "Inconsistent conditional weight")
            mass = a+b
            strict.append((mass+x[0]+u[0], i))
            mixed.append((mass+y[0]+v[0], i))
        direct = planner.cells(full ^ short, known ^ short)[0]
        if not direct:
            return mass, (0, -1), (0, -1)
        unresolved[known] += mass
        insist(known.bit_count() < budget, "Too many diagonal questions")
        if direct+known.bit_count() <= budget:
            mixed.append((mass*direct, -1))
        return mass, min(strict), min(mixed)

    total, pure, batch = optimize(0, 0)
    insist(total == sum(weights.values()), "Prior mass changed")

    @lru_cache(None)
    def order(known):
        if known.bit_count() == budget:
            insist(unresolved[known] == 0, "Fixed plan unfinished")
            return 0, ()
        def item(i):
            cost, rest = order(known | (1 << i))
            return cost+unresolved[known], (i,)+rest
        return min(map(item, bits(full ^ known)))

    fixed, seq = order(0)
    summary, decisions = {}, {}
    for kind, expected in enumerate((fixed, pure[0], batch[0])):
        name = ("fixed_stop", "adaptive", "adaptive_batch")[kind]
        plan = {}
        depth = Counter()
        def visit(known, short):
            mass, one, two = optimize(known, short)
            if kind == 0:
                i = seq[known.bit_count()] if planner.cells(full ^ short, known ^ short)[0] else -1
            else:
                i = (one if kind == 1 else two)[1]
            if i < 0:
                edges = planner.finish(full ^ short, known ^ short)
                insist(kind == 2 or not edges, "Unexpected terminal question")
                insist(known.bit_count()+len(edges) <= budget, "Overspent")
                depth[known.bit_count()+len(edges)] += mass
                plan[known, short] = edges
                return
            plan[known, short] = i
            step = known | (1 << i)
            visit(step, short)
            visit(step, short | (1 << i))

        visit(0, 0)
        insist(sum(depth.values()) == total and sum(d*w for d, w in depth.items()) == expected,
               "Cost replay disagrees with DP")
        # Independently send each complete diagonal assignment through
        # the selected policy without consulting any conditional DP masses.
        histogram = Counter()
        for status, weight in weights.items():
            checked = 0
            while True:
                action = plan[checked, status & checked]
                if isinstance(action, tuple):
                    histogram[checked.bit_count()+len(action)] += weight
                    break
                insist(not checked >> action & 1, "Repeated diagnostic")
                checked |= 1 << action
        insist(histogram == depth, "Prior-weighted forward replay disagrees")
        summary[name] = dict(mean=str(Fraction(expected, total)), weighted=expected, depths=dict(depth),
                             nodes=len(plan), terminal_batches=sum(
                                 isinstance(v, tuple) and len(v) > 0 for v in plan.values()))
        decisions[name] = plan
    summary.update(fixed_order=list(seq), fixed_schedules_by_count=dict(sizes),
                   states=optimize.cache_info().currsize, mass=total)
    optimize.cache_clear()
    order.cache_clear()
    return summary, decisions
