"""Synthesize a binary tree on surviving clean and once-flipped hypotheses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter
from functools import lru_cache

N = 31
HALF = (1 << N) - 1
ALL = HALF | (HALF << N)


def capacity(depth):
    bound = 0
    for h in range(1, depth+1):
        bound = 2*bound + max(1, h-2)
    return bound


def questions():
    # Bit i and i+31 have the same discrepancy i-15 and opposite primary bits.
    # Complementary predicates are equivalent up to exchanging the children.
    for pivot in range(N):
        classes = [0]*7
        for x in range(2*N):
            gap = (x % N + 32*(x//N) - pivot) % 64
            level = (gap & -gap).bit_length()-1 if gap else 6
            classes[level] |= 1 << x
        for code in range(2, 128, 2):
            yes = sum(v for k, v in enumerate(classes) if (code >> k) & 1)
            yield pivot, code, yes


def weight(free, spent, h):
    f = (free & (free >> N)).bit_count()
    m = ((free & (spent >> N)) | (spent & (free >> N))).bit_count()
    s = (spent & (spent >> N)).bit_count()
    return (h+2)*f + 2*m + s


def construct(depth=9):
    queries = tuple(questions())
    counts = Counter()

    @lru_cache(None)
    def search(free, spent, h, once, twice, thrice):
        live = free | spent
        if not live & HALF or not live >> N:
            return int(bool(live >> N))
        if not h or weight(free, spent, h) > capacity(h):
            return None
        counts[h] += 1
        limit = capacity(h-1)
        options, seen = [], set()
        for pivot, code, mask in queries:
            if (thrice >> pivot) & 1:
                continue
            yes = live & mask
            if yes in (live, 0) or yes in seen:
                continue
            # This skips other ways to make this partition with different
            # remaining copies. Only a successful witness is conclusive.
            seen.update((yes, live ^ yes))
            a = free & mask
            b = free ^ a
            one = (a, (spent & mask) | b)
            zero = (b, (spent & ~mask) | a)
            left, right = weight(*zero, h-1), weight(*one, h-1)
            if max(left, right) > limit:
                continue
            volume = max(h*f.bit_count()+s.bit_count() for f, s in (zero, one))
            score = max(left, right), left+right, volume, code.bit_count(), pivot, code
            options.append((score, zero, one))
        for score, zero, one in sorted(options):
            pivot, code = score[-2:]
            key = 1 << pivot
            rest = h-1, once | key, twice | (once & key), thrice | (twice & key)
            right = search(*one, *rest)
            if right is None:
                continue
            left = search(*zero, *rest)
            if left is not None:
                return pivot-15, code, left, right
        return None

    tree = search(ALL, 0, depth, 0, 0, 0)
    if tree is None:
        raise ValueError("No witness found by this heuristic")
    return tree, counts


def decide(tree, contact):
    """Requests are chosen solely from the previous messages."""
    used = Counter()
    while not isinstance(tree, int):
        pivot, code, zero, one = tree
        if used[pivot] == 3:
            raise ValueError("Bank exhausted")
        reply = contact(pivot, used[pivot], code)
        used[pivot] += 1
        if reply not in (0, 1):
            raise ValueError("Nonbinary peer message")
        tree = one if reply else zero
    return tree
