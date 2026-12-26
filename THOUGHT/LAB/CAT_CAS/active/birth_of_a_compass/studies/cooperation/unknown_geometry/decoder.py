"""Recover the possible arrangements and ask at most one question about a setting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blocks.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from functools import cache

from blind import question
from deeper import shapes
from rejections import demand


@cache
def index(n, h):
    groups = defaultdict(list)
    for tree, key in shapes(n, h):
        groups[key].append(tree)
    return dict(groups)


def candidates(cards, h=7):
    """Invert unordered local frequencies in the tested domain."""
    n = len(cards)
    demand(1 <= n <= 25 and h in (6, 7), "Outside the checked domain")
    rows = [tuple(sorted(row)) for row in cards]
    demand(all(w[:2] == (1, 1) and all(x > 0 and x % 2 == 0 for x in w[2:])
               and sum(w) == 2*n and len(w) <= h+2 for w in rows), "Malformed profile")

    def recover(words, level):
        if len(words) == 1:
            return ["."] if words == (b"",) else []
        if level == 0 or any(not w for w in words):
            return []
        large = max(w[-1] for w in words)
        small = len(words)-large
        if not 1 <= small <= large:
            return []
        if small == large:
            # Each half sees the other as one equal-size class. Try every
            # half profile that fits and require its exact multiset remainder.
            if any(w[-1] != large for w in words):
                return []
            counts = Counter(w[:-1] for w in words)
            choices = index(large, level-1)
            result = []
            for key, left in choices.items():
                if not Counter(key) <= counts:
                    continue
                remainder = tuple(sorted((counts-Counter(key)).elements()))
                for x in left:
                    for y in choices.get(remainder, ()):
                        if x <= y:
                            result.append("+"+x+y)
            return result
        # The larger child is too small to contain a proper subtree of
        # its own size. Its size can occur only in the smaller child's cards.
        a = tuple(w[:-1] for w in words if w[-1] == large)
        b = [w for w in words if w[-1] != large]
        if len(a) != small or any(small not in w for w in b):
            return []
        rest = tuple(sorted(w.replace(bytes([small]), b"", 1) for w in b))
        return ["+"+min(x, y)+max(x, y) for x in recover(a, level-1)
                for y in recover(rest, level-1)]

    words = tuple(sorted(bytes(x//2 for x in w[2:]) for w in rows))
    result = tuple(sorted(recover(words, h)))
    demand(result and len(result) == len(set(result)), "No consistent hierarchy")
    return result


def resolve(cards, ask, h=7):
    """ask(source_profile, recipient_profile, sizes_for_yes) is the only live link."""
    group = candidates(cards, h)
    if len(group) == 1:
        return group
    probe, _ = question(group)
    if probe is None:
        return group
    src, dst, yes, answers = probe
    bit = ask(src, dst, yes)
    demand(type(bit) is bool, "Expected one bit")
    surviving = tuple(t for t, mask in zip(group, answers) if mask & (1 << bit))
    demand(surviving, "Impossible answer")
    return surviving


def quote(cards, ask, exact_depth, h=7):
    """Price any survivor. exact_depth solves the known one-fault game on its input."""
    remaining = resolve(cards, ask, h)
    t = remaining[0]
    return 3*len(cards)+t.count("+.."), exact_depth(t)
