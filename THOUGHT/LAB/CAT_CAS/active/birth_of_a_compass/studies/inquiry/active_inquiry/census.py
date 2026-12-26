"""Exhaust all canonical menus and parity restrictions independently of the sensor fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from itertools import product


def parity(x, mask):
    return (x & mask).bit_count() % 2


def classes(starts):
    groups = {}
    for mask in range(1, 16):
        key = tuple(parity(x ^ starts[0], mask) for x in starts)
        if any(key):
            groups.setdefault(key, []).append(mask)
    return list(groups.values())


def census():
    evens = [x for x in range(8) if parity(x, 15) == 0]
    odds = [x for x in range(8) if parity(x, 15) == 1]
    menus = checks = useful = null = 0
    for missing in evens:
        train = [x for x in range(16) if not parity(x, 15) and x not in (missing, 15-missing)]
        pairs = classes(train)
        if len(pairs) != 7 or any(len(g) != 2 or g[0] ^ g[1] != 15 for g in pairs):
            raise ValueError("Unexpected version space")
        for new, reverse, a, b in product(odds, range(2), range(2), range(2)):
            menu = [[missing, 15-missing][::1-2*a], [new, 15-new][::1-2*b]][::1-2*reverse]
            menus += 1
            for left, right in pairs:
                separation = []
                for offer in menu:
                    # Align the two labels on the first training state.
                    sep = [parity(x ^ train[0], left) != parity(x ^ train[0], right)
                           for x in offer]
                    if sep[0] != sep[1]:
                        raise ValueError("Different answers at opposite ends")
                    separation.append(sep[0])
                checks += 1
                useful += int(separation[1-reverse])
                null += int(separation[reverse])
            if len(classes(train + menu[reverse])) != 7:
                raise ValueError("Even completion changed ambiguity")
            if len(classes(train + menu[1-reverse])) != 15:
                raise ValueError("Odd completion left ambiguity")
    return dict(held_even=len(evens), offered_odd=len(odds), menus=menus,
                aliases=len(pairs), comparisons=checks, marked_useful=useful, marked_null=null)
