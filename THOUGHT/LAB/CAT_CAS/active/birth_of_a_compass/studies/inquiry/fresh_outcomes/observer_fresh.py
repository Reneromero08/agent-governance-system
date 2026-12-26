"""Keep all candidate masks until evidence on fresh randomized observations permits a choice.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fresh.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from typing import NamedTuple


BUDGETS = (128, 256, 512)
RULES = ("mixture", "level", "memory")
THRESHOLD = 800
PARITY = tuple(tuple((x & k).bit_count() % 2 for k in range(8)) for x in range(8))
SEVEN = tuple(7**n for n in range(max(BUDGETS)+1))
THREE = tuple(3**n for n in range(max(BUDGETS)+1))


class Decision(NamedTuple):
    mask: int | None
    cost: int
    n: int
    reason: str


def numerators(n, ones, repeats):
    # Both scores share denominator 2 * 4**n. The first memory
    # prediction is fair, leaving n-1 bets on consecutive residuals.
    return SEVEN[ones]+SEVEN[n-ones], THREE[repeats] << (n+2)


def assess(stream, budgets=BUDGETS, rules=RULES):
    """One forward pass. Each rule stops at its first threshold crossing."""
    if not budgets or tuple(sorted(set(budgets))) != budgets or budgets[-1] > max(BUDGETS):
        raise ValueError("Expected increasing supported budgets")
    if not rules or not set(rules) <= set(RULES):
        raise ValueError("Unknown policy")
    observations = iter(stream)
    counts, repeat, last = [0]*8, [0]*8, [-1]*8
    paid = n = 0
    decisions, panels = {}, {}
    for budget in budgets:
        # Do not even see the next command until its worst price is covered.
        while paid+4 <= budget and len(decisions) < len(rules):
            x, y = next(observations)
            if x not in range(8) or y not in (0, 1):
                raise ValueError("Expect a three-switch command and a binary outcome")
            paid += 1+x.bit_count()
            n += 1
            cutoff = THRESHOLD << (2*n+1)
            candidates = [[], [], []]
            for h, parity in enumerate(PARITY[x]):
                z = parity ^ y
                counts[h] += z
                repeat[h] += int(z == last[h])
                last[h] = z
                level, memory = numerators(n, counts[h], repeat[h])
                if level+memory >= 2*cutoff:
                    candidates[0].append(h)
                if level >= cutoff:
                    candidates[1].append(h)
                if memory >= cutoff:
                    candidates[2].append(h)
            for rule, crossing in zip(RULES, candidates, strict=True):
                if rule in rules and rule not in decisions and crossing:
                    decisions[rule] = (Decision(crossing[0], paid, n, "identified")
                                       if len(crossing) == 1 else Decision(None, paid, n, "tie"))
        panels[str(budget)] = {k: decisions.get(k, Decision(None, paid, n, "cap")) for k in rules}
    return panels


def compatible(decision, allow_proxy=False):
    """A statement about the physical task also needs a trustworthy endpoint."""
    return tuple(range(8)) if decision.mask is None or allow_proxy else (decision.mask,)


def predict_changes(mask, commands):
    if len(commands) % 2:
        raise ValueError("Incomplete validation pair")
    return tuple(PARITY[commands[i] ^ commands[i+1]][mask]
                 for i in range(0, len(commands), 2))
