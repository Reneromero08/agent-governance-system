"""Certify that ten replies cannot guarantee equal clean transcripts after eight answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations

from game import game
from wire import Calibration, exclude_calibration, insist, synthesize


def depth_bound(p, clean):
    """Permit all hoped-for pairs and exclude every remaining triple.

    Equality on a set implies equality on every subset. Work with exact
    renamings of complete tables here. The marginal cell supports alone
    need not characterize an arbitrary subset.
    """
    ids = {t: j for j, t in enumerate(p.tables)}

    def act(j, order):
        table = p.tables[j]
        return ids[bytes(table[e] for e in order)]

    origins = defaultdict(list)
    for perm in permutations(p.names):
        order = [p.index[perm[i], perm[j]] for i, j in p.edges]
        origins[act(0, order)].append((order, perm))
    insist(len(origins) == 315 and {len(v) for v in origins.values()} == {128}, "Relabeling")
    moves = [tuple(act(j, u) for j in range(315)) for u, _ in origins[0]]

    def reject(members, mode="clean", d=10):
        worlds = sum(1 << j for j in members)
        stable = [perm for i in members for u, perm in origins[i]
                  if all(act(w, u) in members for w in members)]
        counts, covered = Counter(), set()
        for low in combinations(p.names, 4):
            if low in covered:
                continue
            orbit = {tuple(sorted(perm[j] for j in low)) for perm in stable}
            insist(low in orbit and not orbit & covered, "Invalid bank orbit")
            covered.update(orbit)
            # The Python solver includes every bank, including ones
            # losing to a conflict before any question. Independently
            # challenge the remaining clean cases using Rust.
            possible, trace = game(p, worlds, low, d, mode)
            insist(not possible, ("Unexpected short policy", members, mode, low))
            if mode == "clean" and trace["states"]:
                try:
                    synthesize(p, worlds, d, clean, low)
                except ValueError as exc:
                    if str(exc) != "No joint upper witness":
                        raise
                else:
                    raise ValueError("Rust found an overlooked policy")
                counts["rust"] += 1
            counts.update(trace)
            counts["orbits"] += 1
        insist(len(covered) == 70, "Unexamined bank")
        counts.update(banks=len(covered))
        return counts

    pairs, allowed, tested = {}, set(), set()
    for b in range(1, 315):
        if b in tested:
            continue
        orbit = {m[b] for m in moves}
        insist(not orbit & tested, "Bad pair orbit")
        tested.update(orbit)
        row = dict(size=len(orbit))
        if b in (9, 12):
            # These are allowances in a lower bound. No assertion of
            # existence is necessary to grant either orbit.
            allowed.update(orbit)
        else:
            row["rejected"] = reject((0, b))
        pairs[b] = row
    insist(len(tested) == 314, "Incomplete pairs")
    print("Clean depth 10, pair types", len(pairs), flush=True)

    adj = {i: {act(j, v[0][0]) for j in allowed} for i, v in origins.items()}
    links = {(1 << i) | (1 << j) for i in adj for j in adj[i]}
    insist(all(i in adj[j] and i != j for i in adj for j in adj[i]), "Bad pair relation")
    triangles = {(i, j) for i, j in combinations(sorted(allowed), 2) if j in adj[i]}
    triples, seen = [], set()
    for b, c in sorted(triangles):
        if (b, c) in seen:
            continue
        orbit = {tuple(sorted((m[b], m[c]))) for m in moves}
        insist(orbit <= triangles and not orbit & seen, "Invalid triangle")
        seen.update(orbit)
        triples.append(dict(second=b, third=c, size=len(orbit), rejected=reject((0, b, c))))
    insist(seen == triangles, "Missing triangle")
    print("Clean depth 10, triple types", len(triples), flush=True)
    audit = exclude_calibration(Calibration(p, "speed", links), 8)

    # Additional local question on the two-world endpoints surviving
    # the switching obstruction. Even a changing-wiring controller cannot
    # solve this class in nine. The matching upper witness is replayed.
    switching = reject((0, 9), "switch", 9)
    key = p.signature(1 | (1 << 9))[0]
    return dict(pairs=pairs, triples=triples, compatible=len(links), triangles=len(triangles),
                excluded=10, calibration=audit, switch9=switching, pair_code=key.hex())
