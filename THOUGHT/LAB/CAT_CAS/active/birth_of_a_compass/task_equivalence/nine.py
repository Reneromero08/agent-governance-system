"""Search nine-reply trees on the 47 to 49 decision classes that can fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from functools import cache
from itertools import combinations
from math import gcd

from exclusion import join, possible


def normalize(hard):
    """Permute subtrees of equal size. Keep group 15 fixed."""
    def rec(slots):
        if len(slots) == 1:
            return (slots[0] in hard,), slots
        parts = [rec(slots[j::2]) for j in range(2)]
        if 15 not in slots:
            parts.sort(reverse=True, key=lambda a: a[0])
        (a, sa), (b, sb) = parts
        return sum(zip(a, b), ()), sum(zip(sa, sb), ())

    mask, order = rec(tuple(range(16)))
    return tuple(i for i, bit in enumerate(mask) if bit), order


def profiles(h):
    return sorted({normalize(p)[0] for p in combinations(range(15), h)})


def easy(hard):
    return len(hard) < 2 or (len(hard) == 2 and any(i % 2 == 0 for i in hard)
                              and all(i % 4 != 3 for i in hard))


def groups(hard):
    return tuple(range(16))+tuple(range(15))+tuple(range(16))+tuple(hard)


def queries(hard):
    # Label p is private to pivot p. Each soft quartet has a third
    # (central) label 31+i. Hard quartets have a private pair per pivot.
    for p in range(31):
        i = p % 16
        other = 31+i if p < 16 or i not in hard else 47+hard.index(i)
        levels = [32 if x == p else 64 if i in hard and x == other else gcd(16, j-i)
                  for x, j in enumerate(groups(hard))]
        for code in range(2, 128 if i in hard else 64, 2):
            mask = sum(1 << x for x, bit in enumerate(levels) if bit & code)
            yield p, code, mask, (1 << p) | (1 << other)


def search(hard):
    n = 47+len(hard)
    masks = list(queries(hard))
    local = tuple(sum(1 << x for x, value in enumerate(groups(hard)) if i == value)
                  for i in range(16))
    extra = sum(1 << i for i in hard)

    def partners(bits):
        # Local pair with each pivot's privileged label. Used for ranking.
        base = ((bits >> 31) & 65535)*65537
        for j, i in enumerate(hard):
            base = (base & ~(1 << (i+16))) | (((bits >> (47+j)) & 1) << (i+16))
        return base

    def weight(f, s, k):
        a, b = f & ((1 << 31)-1), s & ((1 << 31)-1)
        c, d = partners(f), partners(s)
        return (k+2)*(a & c).bit_count()+2*((a & d) | (b & c)).bit_count()+(b & d).bit_count()

    def project(f, s, slots):
        if len(slots) == 1:
            m, = slots
            return 5*(f & m).bit_count()+(s & m).bit_count()
        return join(project(f, s, slots[::2]), project(f, s, slots[1::2]))

    @cache
    def visit(f, s, k, one, two, three, four):
        live = f | s
        if live.bit_count() == 1:
            return live.bit_length()-1
        if k <= 0 or (k >= 4 and not possible(project(f, s, local), k)):
            return None
        options, seen = [], set()
        for p, code, mask, pair in masks:
            key = 1 << p
            if key & (four | (three & ~extra)):
                continue
            if f & pair == pair:
                if (not key & extra or one & key) and mask & pair in (0, pair):
                    continue
                if key & extra and f & local[p] == local[p] and mask & local[p] in (0, local[p]):
                    continue
            yes = mask & live
            if not yes or yes == live or yes in seen:
                continue
            # Heuristic deduplication can miss a witness. Only successes count.
            seen.update((yes, live ^ yes))
            x, y = f & mask, f & ~mask
            left, right = (y, (s & ~mask) | x), (x, (s & mask) | y)
            cost = max(u.bit_count()*k+v.bit_count() for u, v in (left, right))
            if cost > 1 << (k-1):
                continue
            rank = cost, max(weight(*child, k-1) for child in (left, right)), p, code
            options.append((rank, left, right))

        for (_, _, p, code), left, right in sorted(options):
            key = 1 << p
            args = k-1, one | key, two | (one & key), three | (two & key), four | (three & key)
            swap = left[0].bit_count() < right[0].bit_count()
            a, b = (right, left) if swap else (left, right)
            first = visit(*a, *args)
            if first is None:
                continue
            second = visit(*b, *args)
            if second is not None:
                return (p, code, second, first) if swap else (p, code, first, second)
        return None

    tree = visit((1 << n)-1, 0, 9, 0, 0, 0, 0)
    visit.cache_clear()
    if tree is None:
        raise ValueError(("No tree found", hard))
    return tree
