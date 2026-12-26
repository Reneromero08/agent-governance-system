"""Independently reject short calibration strategies and short joint deployment policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product

from groups import bits, insist


def exclude_calibration(solver, depth):
    """The search suggests representatives. Recheck every losing split and relabeling."""
    p, task = solver.panel, solver.target
    insist(solver.search(p.all, depth) is None, "Calibration depth attainable")
    records, count = solver.failures, Counter()
    # Reconstruct cell supports directly. Every calibration set is an
    # intersection of conditions on cells. A support key is sufficient
    # only after checking its closure under all possible wirings.
    one = [tuple(sum(1 << j for j, w in enumerate(p.tables) if w[e] == k)
                 for k in (1, 2, 3)) for e in range(len(p.edges))]
    unions = [[sum(row[k] for k in range(3) if code >> k & 1)
               for code in range(8)] for row in one]
    swappable = [tuple(w[e] == 3 for e in range(len(p.edges))) for w in p.tables]
    matching = [tuple(w[e] == 1 for e in range(len(p.edges))) for w in p.tables]
    covers = [sum(1 << j for j, w in enumerate(p.tables)
                  if all((i in side) != (k in side) for e, (i, k) in enumerate(p.edges)
                         if w[e] == 1))
              for side in combinations(p.names, p.n//2)]
    cap = max(w.bit_count() for w in covers)

    @lru_cache(None)
    def checked_key(w):
        key, perm = p.signature(w)
        insist(sorted(perm) == list(p.names), "Invalid renaming")
        recovered = p.all
        for (i, j), code in zip(p.edges, key, strict=True):
            pair = tuple(sorted((perm[i], perm[j])))
            e = p.edges.index(pair)
            recovered &= unions[e][code]
        insist(recovered == w, "Insufficient support signature")
        return key

    @lru_cache(None)
    def blocked(w, d):
        if task == "place":
            if w.bit_count() > cap << d:
                return True
            if d == 0:
                return all(w & ~valid for valid in covers)
        elif task in ("split", "combined"):
            if max(Counter(swappable[j] for j in bits(w)).values()) > 1 << d:
                return True
            if task == "combined" and d == 0:
                return w.bit_count() > 1 and w not in solver.links
        elif task == "matching":
            if len({matching[j] for j in bits(w)}) > 1 << d:
                return True
        elif task == "tree":
            if w.bit_count() > 1 << d:
                return True
        elif task == "speed":
            if w.bit_count() > 2 << d:
                return True
            if d == 0:
                return w.bit_count() == 2 and w not in solver.links
        else:
            raise ValueError(task)
        return d > 0 and (d, checked_key(w)) in records

    for (d, key), w in sorted(records.items()):
        insist(1 <= d <= depth and checked_key(w) == key, "Damaged calibration record")
        if task == "combined":
            # At any earlier stop grant unlimited deployment time.
            # Even then, two wirings with the same top split conflict.
            insist(len({swappable[j] for j in bits(w)}) < w.bit_count(),
                   "Earlier stop allowed in this relaxation")
        else:
            insist(blocked(w, 0), "Task can already be finished")
        count["rows"] += 1
        for masks in one:
            # A predicate on up to three sizes is constant, an equality
            # or its complement. Constant replies cannot help.
            for yes in masks:
                a, b = w & yes, w & ~yes
                if a and b:
                    insist(blocked(a, d-1) or blocked(b, d-1), "Unrefuted calibration query")
                    count["splits"] += 1
    insist(blocked(p.all, depth), "Missing root exclusion")
    count.update(excluded=depth, checked_keys=checked_key.cache_info().currsize)
    return count


def exclude_deployment(p, worlds, low, depth):
    """Separate Python game using explicit setting equivalence classes.

    A distinct label clean in any wiring needs d+1 transcripts. A label
    that survives only after one inversion needs at least one. Worlds
    supporting the same label never count twice in this bound.
    """
    members = list(bits(worlds))
    n = p.n
    rows = []
    pairs = []
    for i in p.names:
        for w in members:
            seen = tuple(p.tables[w][p.index[i, j]]+1 if i != j else 0 for j in p.names)
            pairs.append((i, seen))
            for bit in (0, 1):
                row = list(seen)
                row[i] = bit
                rows.append(row)
    collisions = [0]*len(pairs)
    for k, (i, a) in enumerate(pairs):
        for t, (j, b) in enumerate(pairs[:k]):
            if i != j and all(a[z] == b[z] for z in p.names if z not in (i, j)):
                collisions[k] |= 1 << t
    # Worlds are interleaved by family, independently of the constructor.
    stride = 2*len(members)
    first = sum(3 << (i*stride) for i in p.names)
    full = (1 << len(rows))-1
    count = Counter()
    questions = []
    for column in zip(*rows):
        atoms = [sum(1 << j for j, x in enumerate(column) if x == v) for v in sorted(set(column))]
        questions.append([sum(u for u, k in zip(atoms, choice) if k)
                          for choice in product((0, 1), repeat=len(atoms)) if choice[0] and not all(choice)])

    def labels(mask):
        overlap = mask
        for k in range(2, stride, 2):
            overlap |= mask >> k
        return (overlap & first).bit_count()

    def stock_failure(clean, live, bank):
        tight = 0
        for k, (piv, _) in enumerate(pairs):
            if live & 3 == 3:
                cost = 1+(clean & 3).bit_count()
                if bank[piv] < cost:
                    return True
                if bank[piv] == cost:
                    if tight & collisions[k]:
                        return True
                    tight |= 1 << k
            clean >>= 2
            live >>= 2
        return False

    @lru_cache(60000)
    def lose(d, clean, live, bank):
        size = labels(live)
        if size <= 1:
            return False
        if size+d*labels(clean) > 1 << d or stock_failure(clean, live, bank):
            return True
        count["states"] += 1
        for j, choices in enumerate(questions):
            if not bank[j]:
                continue
            smaller = bank[:j]+(bank[j]-1,)+bank[j+1:]
            seen = set()
            for mask in choices:
                a = mask & live
                b = live ^ a
                if not a or not b or min(a, b) in seen:
                    continue
                seen.add(min(a, b))
                count["splits"] += 1
                # In either child all clean rows remain possible. A row
                # already contradicted must agree with this reply.
                left, right = (a & clean, a | clean), (b & clean, b | clean)
                if any(labels(y)+(d-1)*labels(x) > 1 << (d-1) or stock_failure(x, y, smaller)
                       for x, y in (left, right)):
                    continue
                if not lose(d-1, *left, smaller) and not lose(d-1, *right, smaller):
                    return False
        return True

    bank = tuple(3 if j in low else 4 for j in p.names)
    rejected = lose(depth, full, full, bank)
    lose.cache_clear()
    insist(rejected, "A shorter deployment is possible")
    count.update(allocations=1)
    return count
