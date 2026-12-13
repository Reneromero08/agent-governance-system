"""Recover attainable faces and find the cheapest possible proof in each population.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from collections import Counter
from functools import cache
from itertools import combinations, product

from wiring import HOME, POPULATIONS, check, digest, encode, library, seal, source_hashes
from evidence import ALL, POSITIVE, covers, images

PIN = "8b7c3d212474009156a379ab624da46d9ec4fc92de4f3a7234408a0c6ebd29c8"


def menus(width):
    # Encode perfect, weak, exceptional by bits 1, 2, 4 of the type mask.
    # Each command can be used at most once per action. A fresh map per
    # purchase makes the set of feasible types intersect across packets.
    best = {7: (0, 0, 0)}
    for p in range(1, 256):
        if p.bit_count() > width:
            continue
        outcomes = [{p & m for m in images(v)} for v in (0, 36, 102)]
        for h in set.union(*outcomes):
            types = sum((h in replies) << i for i, replies in enumerate(outcomes))
            best[types] = min(best.get(types, (100,)), (p.bit_count(), p, h))
    # Even if we relaxed the disjointness rule, no longer sequence can
    # improve upon a cheapest single packet for any nonempty intersection.
    for a, b in product(best, repeat=2):
        if a & b:
            check((a & b) in best and best[a & b][0] <= best[a][0]+best[b][0], "Missing conjunction")
    return best


def attainable(width):
    best = menus(width)
    masks, groups = library()
    result = {}
    for choice in product(best, repeat=3):
        def possible(b):
            return all(t & (1 << (loss.bit_count()//2)) for t, loss in zip(choice, masks[b]))
        f = sum(1 << x for x, mids in enumerate(groups) if any(map(possible, mids)))
        if f:
            packets = tuple(best[k] for k in choice)
            result[f] = min(result.get(f, (100,)), (sum(c for c, _, _ in packets), packets))
    return result


def cube():
    result = {}
    for axes in product("01*", repeat=3):
        f = sum(1 << x for x in range(8) if all(s == "*" or int(s) == x >> i & 1
                                               for i, s in enumerate(axes)))
        result[f] = "".join(axes)
    check(len(result) == 27, "Missing cube face")
    return result


def cheapest(j, faces):
    # Seek a history compatible with j ruling out ALL opposite populations.
    # Every successful continuation must exclude the chosen opponent at
    # some step. Intersection commutes, so that step may come first.
    opposite = (ALL ^ POSITIVE) if POSITIVE >> j & 1 else POSITIVE
    asks = [(covers(f), price, f) for f, (price, _) in faces.items() if price and covers(f) >> j & 1]
    exclude = {i: [q for q in asks if not q[0] >> i & 1] for i in range(70) if opposite >> i & 1}

    @cache
    def solve(rest):
        if not rest:
            return 0, ()
        actions = min((qs for i, qs in exclude.items() if rest >> i & 1), key=len)
        choices = []
        for accepted, price, f in actions:
            later = solve(rest & accepted)
            if later is not None:
                choices.append((price+later[0], (f,)+later[1]))
        return min(choices, default=None)

    certificate = solve(opposite)
    solve.cache_clear()
    if certificate is None:
        check(any(not qs for qs in exclude.values()), "Missing indistinguishable opponent")
        return None
    remaining = ALL
    for f in certificate[1]:
        remaining &= covers(f)
    check(remaining >> j & 1 and not remaining & opposite, "Wrong proof")
    return certificate


def negative_pairs(faces):
    # A positive population has the three singletons and just one other
    # profile. Only faces missing all singletons constrain the fourth.
    forced = [f for f in faces if not f & ((1 << 1) | (1 << 2) | (1 << 4))]
    pairs = []
    for a, b in combinations(forced, 2):
        if not a & b:
            pairs.append((faces[a][0]+faces[b][0], a, b))
    return pairs


def lower_bounds(faces):
    # For each singleton s take three negative competitors replacing s
    # by zero or by one of its two doubleton neighbors. If the replacement
    # was already present, pad with profile 7 (absent in that case).
    # A face excluding a competitor has to single out s within the truth.
    # Check an additive 7+1+1 lower bound per singleton on every face.
    checked = 0
    for j, target in enumerate(POPULATIONS):
        if not POSITIVE >> j & 1:
            continue
        alternatives = []
        for s in (1, 2, 4):
            for axis in (1, 2, 4):
                w = set(target)-{s}
                w.add(s ^ axis)
                if len(w) == 3:
                    w.add(7)
                i = POPULATIONS.index(tuple(sorted(w)))
                check(not POSITIVE >> i & 1, "Same label competitor")
                alternatives.append((i, 7 if axis == s else 1))
        for f, (price, _) in faces.items():
            if covers(f) >> j & 1:
                bound = sum(v for i, v in alternatives if not covers(f) >> i & 1)
                check(bound <= price, "Invalid certificate lower bound")
                checked += 1
        check(sum(v for _, v in alternatives) == 27, "Wrong certificate price")
    return checked


def report(write=False):
    check(digest("audit.json") == PIN, "Changed primary study")
    labels = cube()
    table = {}
    for width in range(1, 9):
        faces = attainable(width)
        check(faces.keys() <= labels.keys(), "Non-face")
        if width >= 7:
            check(faces.keys() == labels.keys(), "Incomplete faces")
        pairs = negative_pairs(faces)
        optima = []
        for j, support in enumerate(POPULATIONS):
            cert = cheapest(j, faces)
            if not POSITIVE >> j & 1:
                bound = min((c for c, a, b in pairs if covers(a) & covers(b) & (1 << j)), default=None)
                check((cert[0] if cert else None) == bound, "Two-face disagreement")
            optima.append(cert)
        summary = dict(Counter(str(v[0]) if v else "impossible" for v in optima))
        table[width] = dict(faces=len(faces), minima=summary, bounds=lower_bounds(faces))
        if width in (4, 7):
            table[width].update(witnesses=optima, panels=faces)
    record = dict(hashes=source_hashes(HOME, ["certificates.py", "audit.json"]),
                  labels=labels, populations=POPULATIONS, widths=table)
    seal("certificates.json", encode(record), write)
    print("Minimum feasible attempt costs", {k: v["minima"] for k, v in table.items()})
    return record
