"""Bound ambiguity compatible with an eight-reply deployment at minimum stock.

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
from itertools import combinations, permutations

from groups import insist
from limits import exclude_calibration, exclude_deployment
from calibrate import Calibration


def reject_every_bank(p, worlds, d):
    """A minimum bank has four extra copies on four distinct families.

    Check the complement of each candidate set of extras, including
    illegal choices. The verifier catches exterior collisions at the root.
    """
    total = Counter()
    for low in combinations(p.names, p.n//2):
        total.update(exclude_deployment(p, worlds, low, d))
    return total


def speed_bound(p):
    """Any yes/no policy for a set of wirings works for every subset.

    To bound terminal size it suffices to reject triples. We can skip
    every triple containing an already rejected pair. Normalize one of
    its wirings to the first balanced tree, then try every permutation
    preserving that tree on the other two wirings.
    """
    insist(p.n == 8, "Wrong dimensions")
    index = {w: j for j, w in enumerate(p.tables)}

    def rewrite(j, order):
        row = p.tables[j]
        return index[bytes(row[k] for k in order)]

    origins, automorphisms = {}, []
    for perm in permutations(p.names):
        order = [p.index[perm[x], perm[y]] for x, y in p.edges]
        label = rewrite(0, order)
        origins.setdefault(label, order)
        if not label:
            automorphisms.append(order)
    insist(len(origins) == 315 and len(automorphisms) == 128, "Incomplete relabelings")
    action = [tuple(rewrite(i, order) for i in range(315)) for order in automorphisms]
    pairs, allowed, tested = {}, set(), set()
    # The two exceptions are hypotheses from the pilot. Allowing a
    # pair in the lower bound makes the relaxation more permissive.
    for b in range(1, 315):
        if b in tested:
            continue
        orbit = {move[b] for move in action}
        insist(not orbit.intersection(tested), "Incomplete stabilizer")
        tested.update(orbit)
        row = dict(size=len(orbit))
        if b in (9, 12):
            allowed.update(orbit)
        else:
            row["rejected"] = reject_every_bank(p, 1 | (1 << b), 8)
        pairs[b] = row
    links = set()
    adj = {}
    for i, order in origins.items():
        adj[i] = {rewrite(b, order) for b in allowed}
        links.update((1 << i) | (1 << j) for j in adj[i])
    insist(all(i in adj[j] and i != j for i in adj for j in adj[i]), "Asymmetric graph")
    print("Checked pairs", len(pairs), len(links), flush=True)
    triples, covered = [], set()
    for b, c in combinations(sorted(allowed), 2):
        if c not in adj[b] or (b, c) in covered:
            continue
        orbit = {tuple(sorted((move[b], move[c]))) for move in action}
        insist(not covered.intersection(orbit) and
               all(i in allowed and j in allowed and j in adj[i] for i, j in orbit), "Bad orbit")
        covered.update(orbit)
        record = reject_every_bank(p, 1 | (1 << b) | (1 << c), 8)
        triples.append(dict(second=b, third=c, size=len(orbit), rejected=record))
    insist(covered == {(i, j) for i, j in combinations(sorted(allowed), 2) if j in adj[i]},
           "A triple escaped the audit")
    print("Checked triples", len(triples), len(covered), flush=True)
    # The necessary terminal condition is now <= 2 wirings, with any
    # remaining pair in links. Refute even this relaxation at depth 8.
    witness = exclude_calibration(Calibration(p, "speed", links), 8)
    # Exploratory follow-up. If at most 16 total replies suffice, known
    # wiring still needs eight deployment answers. At the eighth calibration
    # reply only a singleton or an allowed pair may remain. At earlier
    # stops grant unlimited time subject to the top-split obstruction.
    # Every wiring is a relabeling of the first one.
    informed = reject_every_bank(p, 1, 7)
    combined = exclude_calibration(Calibration(p, "combined", links), 8)
    return dict(pairs=pairs, triples=triples, compatible=len(links), certificate=witness,
                informed=informed, excluded_total=16, combined=combined)
