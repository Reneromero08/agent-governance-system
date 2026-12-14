"""Price an extra audit for one hidden, context-independent change of wiring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rewire247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from itertools import product

from blind247 import discover
from bound235 import pins
from grade247 import loaded
from learn246 import projected
from learn247 import LEARN, WIDTH, sample, sockets
from peel227 import digest, encoded, mode, need, save

WIRING = "rewire247.json"


def remapped(candidate, requested, active):
    """One spare changes one active singleton into another active subset."""
    base = requested & active
    if candidate is None:
        return base
    anchor, spare, replacement = candidate
    return replacement if base == anchor and requested & spare else base


def compile_audit(width, initial, actions, trace):
    # No physical names, locations of hidden controls, truth table or policy.
    anchors = [1 << k for k in actions]
    active = sum(anchors)
    spare = [1 << k for k in range(width) if k not in actions]
    modes = [0]
    for bit in anchors:
        modes += [s | bit for s in modes]
    obs = [{0: b} for b in initial]
    for i, m, y in trace:
        obs[i][m] = bool(y)
    allowed = [i for i, b in enumerate(initial) if not b]
    need(all(all(m in obs[i] for m in modes) for i in allowed), "Incomplete observed subcube")
    # Baseline-clear rows stay clear even under all candidate substitutions.
    # Use exactly the paid masks on initial warnings to reject candidates.
    candidates = [None]
    for a, b, q in product(anchors, spare, modes):
        if a != q and all(obs[i][q] == bool(y) for i, m, y in trace
                          if not initial[i] and m & active == a and m & b):
            candidates.append((a, b, q))
    representatives = {}
    for i in allowed:
        representatives.setdefault(tuple(obs[i][s] for s in modes), i)

    def build(ids):
        if len(ids) == 1:
            return dict(wiring=ids[0])
        options = []
        for i in representatives.values():
            for a in anchors:
                # Disjoint groups by spare address. Subset sums synthesize
                # balanced group tests. One realizable mask per size suffices
                # for this greedy split; optimality is checked separately.
                possibilities = {0: a}
                for b in spare:
                    weight = sum(c is not None and c[:2] == (a, b) and obs[i][c[2]] != obs[i][a]
                                 for c in (candidates[j] for j in ids))
                    if weight:
                        for n, m in list(possibilities.items()):
                            possibilities.setdefault(n+weight, m | b)
                for n, m in possibilities.items():
                    if 0 < n < len(ids):
                        options.append((max(n, len(ids)-n), m.bit_count(), i, m))
        need(options, "Proposed wirings cannot be separated")
        _, _, i, m = min(options)
        need(m not in obs[i], "Repeated paid question")
        yes = [j for j in ids if obs[i][remapped(candidates[j], m, active)]]
        no = [j for j in ids if j not in yes]
        need(yes and no, "Constant split")
        return dict(ask=[i, m], split=[len(yes), len(no)], yes=build(yes), no=build(no))

    total = 1 + len(anchors)*len(spare)*(len(modes)-1)
    return candidates, build(list(range(len(candidates)))), total


def physical(model, positions):
    if model is None:
        return None
    a, b, q = model
    return projected(a, positions), b.bit_length()-1, projected(q, positions)


def respond(mapping, positions, data, i, m):
    # Independent addressing in original physical order.
    code = projected(m, positions)
    if mapping is not None:
        anchor, spare, target = mapping
        if code == anchor and (m >> spare) & 1:
            code = target
    return data[i][code]


def identify(tree, ask):
    log = []
    while "ask" in tree:
        i, m = tree["ask"]
        bit = ask(i, m)
        log.append([i, m, int(bit)])
        tree = tree["yes" if bit else "no"]
    return tree["wiring"], log


def exercise():
    truth, layout, _, _ = sample()
    pos = sockets(layout)[:3]
    initial = [r[0] for r in truth]
    clean = discover(WIDTH, initial, lambda i, m: respond(None, pos, truth, i, m))
    frozen = loaded()["worlds"]["clean"]
    need(digest(encoded(clean["trace"])) == frozen["trace_sha256"], "Wrong clean history")
    candidates, tree, total = compile_audit(WIDTH, initial, clean["actions"], clean["trace"])
    laws = [physical(c, pos) for c in candidates]
    need(len(set(laws)) == len(laws), "Duplicate wiring")
    by_type = Counter()
    depths = Counter()
    examples = {}
    for j, mapping in enumerate(laws):
        def ask(i, m):
            return respond(mapping, pos, truth, i, m)
        # Re-execute the complete acquisition separately under each surviving
        # alternative. Equality includes all choices, witnesses and the tree.
        need(discover(WIDTH, initial, ask) == clean, "Distinguished before audit")
        result, log = identify(tree, ask)
        need(result == j, "Wrong diagnosis")
        depths[len(log)] += 1
        if mapping is not None:
            a, b, q = mapping
            by_type[f"{a}->{q}"] += 1
            if b == sockets(layout)[3]:
                examples[f"{a}->{q}"] = log
        else:
            examples["clean"] = log
    floor = (len(laws)-1).bit_length()
    print("Hypotheses", total, "remaining", len(laws), "depths", depths,
          "binary floor", floor, "types", by_type, flush=True)
    return dict(inputs=pins("rewire247.py", LEARN, "learn246.py", "blind247.py"),
                proposed=total, surviving=len(laws), by_type=dict(by_type),
                base=len(clean["trace"]), depths=dict(depths), lower=floor, worst=max(depths),
                tree=tree, wiring=laws, examples=examples)


if __name__ == "__main__":
    write = mode()
    save(WIRING, encoded(exercise()), write)
