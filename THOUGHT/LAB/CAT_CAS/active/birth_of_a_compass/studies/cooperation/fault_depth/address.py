"""Find a short binary decision tree for the exact address.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adaptive.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: full recovery in a finite calibration study
"""
from collections import Counter
from functools import cache

from synthesis import ALL, N, capacity, questions, weight


def build():
    masks, counts = list(questions()), Counter()

    @cache
    def search(free, spent, h, once, twice, thrice, four):
        live = free | spent
        if live.bit_count() == 1:
            address = live.bit_length()-1
            return address % N + 32*(address//N)
        if not h or (h+1)*free.bit_count()+spent.bit_count() > 1 << h:
            return None
        counts[h] += 1
        options, seen = [], set()
        bound = capacity(h-1)
        for pivot, code, mask in masks:
            key = 1 << pivot
            if key & four or (key & thrice and pivot >= 15):
                continue
            if pivot >= 15 and (code & 96) in (0, 96) and (free & (free >> N) & key):
                continue
            yes = live & mask
            if yes in (0, live) or yes in seen:
                continue
            # A heuristic shortcut. A different installation could give
            # the same partition and leave different copies available.
            seen.update((yes, live ^ yes))
            a = free & mask
            b = free ^ a
            one, zero = (a, (spent & mask) | b), (b, (spent & ~mask) | a)
            volume = max(h*f.bit_count()+s.bit_count() for f, s in (one, zero))
            if volume > 1 << (h-1):
                continue
            if max(weight(*one, h-1), weight(*zero, h-1)) > bound:
                continue
            rank = volume, max(a.bit_count(), b.bit_count()), pivot, code
            options.append((rank, one, zero))
        for (_, _, pivot, code), one, zero in sorted(options):
            key = 1 << pivot
            rest = h-1, once | key, twice | (once & key), thrice | (twice & key), four | (thrice & key)
            right = search(*one, *rest)
            if right is None:
                continue
            left = search(*zero, *rest)
            if left is not None:
                return pivot-15, code, left, right
        return None

    tree = search(ALL, 0, 10, 0, 0, 0, 0)
    if tree is None:
        raise ValueError("No witness found by the heuristic")
    return tree, counts


def read(tree, contact):
    used = Counter()
    while not isinstance(tree, int):
        t, code, zero, one = tree
        if used[t] >= 3+int(t < 0):
            raise ValueError("No more copies")
        bit = contact(t, used[t], code)
        used[t] += 1
        if bit not in (0, 1):
            raise ValueError("Invalid response")
        tree = one if bit else zero
    return tree % 32-15, tree//32*32
