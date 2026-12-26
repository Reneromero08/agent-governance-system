"""Compare graph predictions with witness lower bounds and deployment programs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations

from octets import Library, check_letters, envelope, insist, size
from stock_model import links
from sixteen import obstruction


def subsets(r):
    for k in range(1, r+1):
        yield from combinations(range(r), k)


def acyclic(arcs, group):
    """Look for a back edge independently of letter supports and policy order."""
    active, done = set(), set()
    def visit(i):
        if i in done:
            return True
        if i in active:
            return False
        active.add(i)
        if not all(visit(j) for j in group if (i, j) in arcs):
            return False
        active.remove(i)
        done.add(i)
        return True
    return all(visit(i) for i in group)


def expected(r, arcs):
    return {(o+i, o+j) for o in (0, r) for i, j in combinations(range(r), 2)
            if (i, j) not in arcs or (j, i) not in arcs}


def certificates(library, arcs, digest):
    """Classify every subset. A failing decision must have a physical obstruction."""
    r = library.r
    witness = library.witnesses(arcs)
    outer = envelope(r, arcs)
    check_letters(r, arcs, witness, outer)
    pairs = set(links(witness))
    insist(pairs == set(links(outer)) == expected(r, arcs), ("Pair disagreement", r, arcs))
    digest.update(b"".join(map(bytes, witness)))
    digest.update(b"".join(map(bytes, outer)))
    possible = []
    for offset in (0, r):
        legal, hidden, blocked = [], [], set()
        for ids in subsets(r):
            low = tuple(i+offset for i in ids)
            predicted = all((i, j) not in arcs or (j, i) not in arcs
                            for i, j in combinations(ids, 2))
            pairwise = all(e in pairs for e in combinations(low, 2))
            insist(pairwise == predicted, ("Switching disagreement", r, low, arcs))
            if pairwise:
                legal.append(low)
            # Propagate a lower certificate only from a previously checked subset.
            inherited = any(low[:k]+low[k+1:] in blocked for k in range(len(low)))
            if inherited or (len(low) > 1 and obstruction(witness, low)):
                blocked.add(low)
            else:
                hidden.append(low)
            insist((low not in blocked) == acyclic(arcs, ids), ("Cycle disagreement", r, low, arcs))
        possible.append((legal, hidden))
    insist(all([tuple(i+r for i in group) for group in a] == b
               for a, b in zip(*possible, strict=True)), "Transpose disagreement")
    return outer, possible


def opposite(r, side):
    start = (1-side)*r
    return tuple(range(start, start+r))


def exhaust(library, audit):
    r = library.r
    edges = list(permutations(range(r), 2))
    digest = sha256()
    histogram = Counter()
    counts = Counter()
    for mask in range(1 << len(edges)):
        arcs = {edge for j, edge in enumerate(edges) if mask >> j & 1}
        outer, possible = certificates(library, arcs, digest)
        s, e = (len(items[-1]) for items in possible[0])
        histogram[s, e] += 1
        for side, (legal, hidden) in enumerate(possible):
            queries = opposite(r, side)
            counts.update(subsets=(1 << r)-1, switching=len(legal), identical=len(hidden))
            for group in legal:
                # A unique transcript also succeeds under switching.
                audit.run(outer, group, queries, group in hidden)
    return dict(graphs=sum(histogram.values()), counts=dict(counts),
                by_savings=[dict(s=s, e=e, graphs=k) for (s, e), k in sorted(histogram.items())],
                differing=sum(k for (s, e), k in histogram.items() if s != e),
                supports=digest.hexdigest())


def challenge(library, arcs, audit, ring=False):
    r = library.r
    digest = sha256()
    outer, possible = certificates(library, arcs, digest)
    sides = []
    for side, (legal, hidden) in enumerate(possible):
        queries = opposite(r, side)
        record = dict(switching=audit.run(outer, legal[-1], queries, False),
                      identical=audit.run(outer, hidden[-1], queries, True),
                      legal=len(legal), hidden=len(hidden))
        if ring:
            all_low = tuple(range(side*r, (side+1)*r))
            insist(legal == hidden+[all_low] and len(legal) == (1 << r)-1, "Wrong minimal set")
            reduced = [audit.run(outer, g, queries, True) for g in hidden if len(g) == r-1]
            insist(len(reduced) == r, "Missing single deletion")
            record["deletions"] = dict(count=len(reduced), worst=max(v["worst"] for v in reduced))
            # Feasibility only. Both branches have a witness in the library.
            for value in (False, True):
                table = envelope(r, arcs, value)
                record["yes" if value else "no"] = audit.run(table, all_low, queries, True)
        sides.append(record)
    return dict(n=size(r), arcs=[list(edge) for edge in sorted(arcs)],
                calibration=r*r-len(arcs), pairs=len(expected(r, arcs)),
                supports=digest.hexdigest(), sides=sides)


def run(audit):
    result = {}
    for r in range(3, 13):
        library = Library(r, audit.rig, 12147701)
        case = dict(witnesses=library.record)
        if r < 5:
            case["exhaust"] = exhaust(library, audit)
            print(r, case["exhaust"], flush=True)
        cycle = {(i, (i+1) % r) for i in range(r)}
        case["ring"] = challenge(library, cycle, audit, True)
        if r in (7, 11):
            squares = {j*j % r for j in range(1, r)}
            dense = {(i, j) for i, j in permutations(range(r), 2) if (j-i) % r in squares}
            order = set(combinations(range(r), 2))
            insist(len(dense) == len(order) and expected(r, dense) == expected(r, order),
                   "Different pair geometry")
            case["squares"] = challenge(library, dense, audit)
            case["ordered"] = challenge(library, order, audit)
        print(r, {k: [v["sides"][0][x]["one"] for x in ("switching", "identical")]
                  for k, v in case.items() if "sides" in v}, flush=True)
        result[r] = case
    return result
