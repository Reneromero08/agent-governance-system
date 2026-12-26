"""Optimize the installed bank by splitting the honest ordinary paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from functools import cache
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "distributed_capacity"))
from planner import check


def partition(table):
    """Find the informative receivers and the peers from the anonymous table."""
    n = len(table)
    axes, peers = [], []
    for i, row in enumerate(table):
        check(len(row) == n and row[i] == 3, "Bad private labels")
        other = {value for j, value in enumerate(row) if j != i}
        check(all(s > 0 and not (s & 3) for s in other), "External alphabet")
        simple = len(other) == 1 and next(iter(other)).bit_count() == 1
        (peers if simple else axes).append(i)
    check(n >= 2, "Too few families")
    check(all(table[p][i].bit_count() == 1 for p in axes for i in peers),
          "Changing peer letter")
    return tuple(axes), tuple(peers)


@cache
def ball(c, lives):
    return sum(comb(c, j) for j in range(min(c+1, lives)))


def allocations(r, extra):
    if r == 0:
        if not extra:
            yield ()
    elif r == 1:
        yield extra,
    else:
        for j in range(extra+1):
            for rest in allocations(r-1, extra-j):
                yield (j,)+rest


@dataclass
class Plan:
    f: int
    stock: list
    axes: list
    screened: list
    low: list
    tree: list


def design(table, f, loan):
    """Every peer has exactly one honest child, so their optimal counts add."""
    check(f in (0, 1), "Projection is exact only through one fault here")
    axes, peers = partition(table)
    n, r, m = len(table), len(axes), len(peers)
    floor = 2*f+1
    # Each bit of 'pool' denotes one distinct vector. Identical vectors
    # can never both survive on their one honest path.
    unique = {}
    for i in peers:
        unique.setdefault(tuple(table[p][i] for p in axes), i)
    words, names = tuple(unique), tuple(unique.values())
    pool = (1 << len(names))-1
    levels = (f+1,)*(2*r)
    rows, fibers = [], []
    for a, p in enumerate(axes):
        cells = tuple(x for q in axes for x in
                      ((1, 2) if p == q else (table[p][q],)*2))
        rows.append(cells)
        lines = {}
        for j, w in enumerate(words):
            key = w[:a]+w[a+1:]
            lines[key] = lines.get(key, 0) | (1 << j)
        fibers.append([(bits, all(table[q][p] & v for q, v in
                                  zip(axes[:a]+axes[a+1:], key)))
                       for key, bits in lines.items()])

    def ceiling(c, lives, group):
        """Bound the honest paths along every fiber, including owner volumes."""
        top = group.bit_count()
        for a in range(r):
            room = 1 << c[a]
            free = room-ball(c[a], lives[2*a])-ball(c[a], lives[2*a+1])
            if free < 0:
                return -1
            if top > free:
                total = sum(min(free if match else room, (bits & group).bit_count())
                            for bits, match in fibers[a])
                top = min(total, top)
        return top

    @cache
    def menus(a, active, group):
        # Merge intersecting live supports, then try every binary partition
        # of the resulting components up to complement.
        clusters = []
        for j, x in enumerate(rows[a]):
            if active >> j & 1:
                for s in clusters[:]:
                    if x & s:
                        x |= s
                        clusters.remove(s)
                clusters.append(x)
        for j, w in enumerate(words):
            if group >> j & 1 and not any(w[a] & x for x in clusters):
                clusters.append(w[a])
        options = []
        for k in range(1, 1 << max(0, len(clusters)-1)):
            mask = sum(x for j, x in enumerate(clusters[1:]) if k >> j & 1)
            hit = tuple(int(bool(x & mask)) for x in rows[a])
            subset = sum(1 << j for j, w in enumerate(words) if group >> j & 1 and w[a] & mask)
            options.append((mask, hit, subset))
        return options

    @cache
    def solve(c, lives, group):
        top = ceiling(c, lives, group)
        if top < 0:
            return -1, None
        active = sum(1 << j for j, v in enumerate(lives) if v)
        # We may stop and give all unselected peers an extra copy.
        best, tree = -1, None
        if active.bit_count() == 1:
            i, x = divmod(active.bit_length()-1, 2)
            best, tree = 0, ["label", 2*axes[i]+x]
        elif not active:
            if group:
                best, tree = 1, ["peer", names[(group & -group).bit_length()-1]]
            else:
                best, tree = 0, ["empty"]
        if best == top:
            return best, tree
        if not top:
            group = 0
        moves = []
        for a, p in enumerate(axes):
            if not c[a]:
                continue
            left = c[:a]+(c[a]-1,)+c[a+1:]
            for mask, hit, subset in menus(a, active, group):
                sides = []
                for bit in (0, 1):
                    vs = tuple(max(0, v-(x != bit)) for v, x in zip(lives, hit))
                    gs = subset if bit else group ^ subset
                    bound = ceiling(left, vs, gs)
                    if bound < 0:
                        break
                    sides.append((bound, vs, gs))
                if len(sides) == 2:
                    potential = sum(z[0] for z in sides)
                    imbalance = max(sum(v)+g.bit_count() for _, v, g in sides)
                    moves.append((-potential, imbalance, p, mask, left, sides))
        for negative, _, p, mask, left, sides in sorted(moves):
            if -negative <= best:
                break
            children = [None, None]
            score = 0
            for b in sorted(range(2), key=lambda b: sides[b][0]):
                _, vs, gs = sides[b]
                value, child = solve(left, vs, gs)
                if value < 0:
                    break
                children[b] = child
                score += value
                if children[1-b] is None and score+sides[1-b][0] <= best:
                    break
            else:
                if score > best:
                    best, tree = score, [p, mask, *children]
                if best == top:
                    break
        return best, tree

    # Stop when even keeping every peer low would fail to improve the bill.
    incumbent, choice, attempts = n+1, None, []
    for extra in range(n+1):
        if extra >= incumbent:
            break
        for over in allocations(r, extra):
            bank = tuple(floor+x for x in over)
            upper = ceiling(bank, levels, pool)
            if upper < 0 or extra+m-upper >= incumbent:
                continue
            kept, tree = solve(bank, levels, pool)
            attempts.append([list(bank), kept])
            if kept >= 0 and extra+m-kept < incumbent:
                incumbent, choice = extra+m-kept, (bank, tree)
    check(choice is not None, "No plan within universal scan bound")
    bank, tree = choice

    def chosen(t):
        if t[0] == "peer":
            yield t[1]
        elif isinstance(t[0], int):
            yield from chosen(t[2])
            yield from chosen(t[3])

    low = sorted(chosen(tree))
    screened = sorted(set(peers)-set(low))
    stock = [floor+(i in screened) for i in range(n)]
    for p, x in zip(axes, bank):
        stock[p] = x
    check(len(set(low)) == len(low) and sum(stock) == n*floor+incumbent, "Peer accounting")
    stats = dict(states=solve.cache_info().currsize, banks=attempts)
    solve.cache_clear()
    menus.cache_clear()
    return Plan(*loan.carry((f, stock, axes, screened, low, tree))), stats


def respond(plan, answer):
    """Run with the transmitted plan and no calibration or target metadata."""
    def separate(others, default, repeat):
        # Each alternative has already spent the one fault. The default
        # can still lie once. Only two yes replies can overrule it.
        for i in others:
            if answer(i, 3) and answer(i, 3):
                return 2*i+answer(i, 2)
        if repeat:
            return 2*default+int(sum(answer(default, 2) for _ in range(3)) >= 2)
        return default

    for j, p in enumerate(plan.screened):
        for r in range(plan.f+1):
            if answer(p, 3):
                if not plan.f:
                    return 2*p+answer(p, 2)
                others = plan.screened[j+1:]+plan.axes+plan.low
                if r == 0:
                    return separate(others, p, True)
                # A prior no makes every remaining possibility clean.
                for i in others:
                    if answer(i, 3):
                        return 2*i+answer(i, 2)
                return 2*p+answer(p, 2)
    node = plan.tree
    while isinstance(node[0], int):
        node = node[2+answer(node[0], node[1])]
    if node[0] == "label":
        return separate(plan.low, node[1], False) if plan.f else node[1]
    if node[0] == "peer":
        i = node[1]
        return (separate([q for q in plan.low if q != i], i, True)
                if plan.f else 2*i+answer(i, 2))
    # Every surviving low peer has used the one fault.
    return separate(plan.low, -1, False)
