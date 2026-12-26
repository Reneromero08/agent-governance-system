"""Costed finite experiments. No import of a domain, sensor, file or hidden key."""

from collections import Counter, defaultdict
from functools import cache
from itertools import permutations


class BudgetError(ValueError):
    pass


def actions_for(rows, actions):
    """An alias cannot be removed by adapting a sequence of those same probes."""
    groups = defaultdict(set)
    for row, action in zip(rows, actions, strict=True):
        groups[tuple(row)].add(action)
    return tuple(a if len(groups[tuple(r)]) == 1 else "?" for r, a in zip(rows, actions))


def design(panel, method="adaptive", hints=None):
    """Compile conditional next experiments, including all forecasts before any read.

    For deterministic responses and a uniform prior the recursion returns total
    cost summed over worlds. No history prefix is needed beyond the live set
    and remaining budget. A constant test costs money and conveys no information.
    """
    rows, price = panel["rows"], panel["prices"]
    raw, cap = panel["actions"], panel["budget"]
    if (not rows or len(rows) != len(raw) or not price or type(cap) is not int or cap < 0
            or any(type(x) is not int or x < 1 for x in price)
            or any(len(r) != len(price) or any(type(x) is not int for x in r) for r in rows)
            or any(type(a) is not int or a not in (0, 1) for a in raw)):
        raise ValueError("invalid finite experiment")
    if method not in ("adaptive", "fixed", "resolve", "pairs", "special"):
        raise ValueError("unknown rule")
    if method == "special" and hints is None:
        raise ValueError("specialist needs public local scores")
    if method != "special" and hints is not None:
        raise ValueError("unexpected information")
    actions = actions_for(rows, raw)
    world, probes = tuple(range(len(rows))), tuple(range(len(price)))
    effort = Counter()

    @cache
    def counts(group):
        return Counter(actions[i] for i in group)

    @cache
    def splits(group):
        effort["expanded_sets"] += 1
        choices = {}
        for j in probes:
            cells = defaultdict(list)
            for i in group:
                cells[rows[i][j]].append(i)
                effort["response_inspections"] += 1
            if len(cells) > 1:
                choices[j] = {k: tuple(cells[k]) for k in sorted(cells)}
        return choices

    def pairs(group):
        return (len(group)**2 - sum(n*n for n in counts(group).values())) // 2

    def greedy(group, choices, j):
        cells = choices[j].values()
        solved = sum(len(cell) for cell in cells if len(counts(cell)) == 1)
        cut = pairs(group) - sum(pairs(cell) for cell in cells)
        if method == "special":
            return (sum(hints[i][j] for i in group),)
        return (solved, cut) if method == "resolve" else (cut, solved)

    @cache
    def decision(group, budget):
        effort["decision_states"] += 1
        if len(counts(group)) == 1:
            return 0, None, 1
        available = splits(group)
        if method == "adaptive":
            results = []
            for j, cells in available.items():
                if price[j] > budget:
                    continue
                cost = len(group) * price[j]
                for child in cells.values():
                    sub = decision(child, budget-price[j])[0]
                    if sub is None:
                        break
                    cost += sub
                else:
                    results.append((cost, j))
            if not results:
                return None, None, 0
            cost, pick = min(results)
            return cost, pick, sum(v == cost for v, _ in results)
        if method == "fixed":
            pick = next(j for j in priority if j in available)
            ties = 1
        else:
            scores = {j: greedy(group, available, j) for j in available}
            pick = max(scores, key=scores.get)
            ties = sum(s == scores[pick] for s in scores.values())
        if price[pick] > budget:
            return None, None, 0
        sub = [decision(child, budget-price[pick])[0] for child in available[pick].values()]
        if None in sub:
            return None, None, 0
        return len(group)*price[pick] + sum(sub), pick, ties

    priority = None
    if method == "fixed":
        best = None
        for priority in permutations(probes):
            decision.cache_clear()
            effort["fixed_orders"] += 1
            cost = decision(world, cap)[0]
            if cost is not None and (best is None or cost < best[0]):
                best = cost, priority
        if best is None:
            raise BudgetError("no admissible order")
        priority = best[1]
        decision.cache_clear()

    def compile_node(group, budget):
        value, j, ties = decision(group, budget)
        if value is None:
            raise BudgetError("cannot guarantee all decisions at this cap")
        if j is None:
            return {"answer": actions[group[0]], "n": len(group)}
        children = splits(group)[j]
        return {"probe": j, "ties": ties, "n": len(group),
                "forecast": {str(k): len(v) for k, v in children.items()},
                "then": {str(k): compile_node(v, budget-price[j]) for k, v in children.items()}}

    tree = compile_node(world, cap)
    cost = decision(world, cap)[0]
    stats = dict(effort, cached_histograms=counts.cache_info().currsize,
                 cached_choices=decision.cache_info().currsize)
    decision.cache_clear()
    counts.cache_clear()
    splits.cache_clear()
    return dict(tree=tree, cost=cost, priority=list(priority) if priority else None, work=stats)


def trace(node, paid, prefix=()):
    """Replay available settings only. Expose incompatible readings and missing requests."""
    accepted = list(prefix)
    while "probe" in node:
        j = node["probe"]
        if j not in paid:
            return accepted, ("request", j)
        key = str(paid[j])
        if key not in node["then"]:
            return accepted, ("conflict", j)
        accepted.append((j, paid[j]))
        node = node["then"][key]
    return accepted, ("answer", node["answer"])


def revise(tree, receipt, index, new_value):
    """Keep the unaffected prefix, invalidate the suffix and reuse addressable readings."""
    if not 0 <= index < len(receipt):
        raise ValueError("invalid edit")
    paid = dict(receipt)
    if len(paid) != len(receipt):
        raise ValueError("ambiguous address")
    node = tree
    for j, val in receipt[:index]:
        if node["probe"] != j:
            raise ValueError("inconsistent prefix")
        node = node["then"][str(val)]
    j = receipt[index][0]
    if node["probe"] != j:
        raise ValueError("wrong edited address")
    paid[j] = new_value
    return trace(node, paid, receipt[:index])
