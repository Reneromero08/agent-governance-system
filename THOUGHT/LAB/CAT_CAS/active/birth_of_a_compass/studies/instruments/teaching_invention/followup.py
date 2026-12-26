"""Post hoc checks of which bits of the frozen instruction affected transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B followup.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from learner import expand, independent
from exhaustive import patterns, subset_xors
from ring import require, turns
from train import LESSON, digest
from run import FROZEN, replay
from blind import recognize


def direction(p, masks):
    """Move toward the more rotation-invariant endpoint after variation."""
    start = len(set(turns(masks[0], p)))
    end = len(set(turns(masks[-1], p)))
    if start == end:
        raise ValueError("Endpoint symmetry is tied")
    return int(end < start)


def untaught(p):
    # No device interface, response law, training data or teacher message.
    base = min(independent(p))
    return base + direction(p, expand(p, base))


def coverage(p):
    """Count solvable nonconstant tables by union over all even masks."""
    limit, half = 1 << p, p//2
    columns = list(patterns(p))
    a, b = subset_xors(columns[:half]), subset_xors(columns[half:])
    nonconstant = ((1 << (limit-1))-1) ^ 1
    solved = 0
    for mask in range(1, limit):
        if mask.bit_count() % 2:
            continue
        hit = nonconstant
        for shift in turns(mask, p):
            hit &= a[shift & ((1 << half)-1)] ^ b[shift >> half]
        solved |= hit
    step = p & -p
    if step < p:
        require(not (solved >> (1 | (1 << step))) & 1, "Odd-cycle obstruction failed")
    return dict(possible=solved.bit_count(), impossible=limit-2-solved.bit_count())


def inclusion_graph(masks):
    """Forget order and join strict inclusions with no intermediate member."""
    below = {m: {a for a in masks if a != m and a & m == a} for m in masks}
    edges = {m: set() for m in masks}
    for m, smaller in below.items():
        for a in smaller:
            if not any(a in below[b] for b in smaller):
                edges[m].add(a)
                edges[a].add(m)
    return edges


def geometry(p, code):
    # The supplied seed is a pattern, but not a legal sensor program.
    masks = (1,) + expand(p, code)
    graph = inclusion_graph(masks)
    require(len(graph) == p, "Repeated masks")
    without = inclusion_graph(masks[1:])
    for i, m in enumerate(masks):
        require(graph[m] == {n for j, n in enumerate(masks) if (i ^ j).bit_count() == 1},
                "Unexpected cover relation")
    dims = []
    for method in "AB":
        coords = recognize(graph, method)
        require(coords and recognize(without, method) is None, "Unexpected cube classification")
        dims.append(len(coords[1]))
    return dict(vertices=len(graph), edges=sum(map(len, graph.values()))//2,
                dimensions=dims, admissible_vertices=len(without),
                admissible_edges=sum(map(len, without.values()))//2)


def analyze(data):
    require(digest(LESSON) == FROZEN, "Training artifact changed")
    result = {}
    for p in (16, 32):
        # All these policies were already run, including both directions
        # of both maximal instruction lists. Reuse their actual logged probes.
        arms = [v for v in data["arms"].values() if v["p"] == p and v["group"] != "sealed"]
        choices = independent(p)
        symmetric = untaught(p)
        one_bit = min(choices) + (data["message"] & 1)
        require(symmetric == one_bit == data["message"], "Different action policy")
        require(all(a["rates"]["taught"] == "1" for a in arms), "Frozen policy failed")
        masks = expand(p, symmetric)
        result[str(p)] = dict(codes=choices, independent_instruction=symmetric,
                              start_rotations=len(set(turns(masks[0], p))),
                              end_rotations=len(set(turns(masks[-1], p))),
                              same_policy_devices=sum(a["n"] for a in arms))
    cubes = {}
    for p in (8, 16, 32):
        masks = (1,) + expand(p, data["message"])
        require(all(m == sum(1 << i for i in range(p) if i & j == i)
                    for j, m in enumerate(masks)), "Unexpected binary subset")
        cubes[str(p)] = geometry(p, data["message"])
        for c in independent(p):
            require(geometry(p, c) == cubes[str(p)], "Geometry requires the lesson")
    return dict(direction=result, cubes=cubes,
                coverage={str(p): coverage(p) for p in range(2, 16, 2)})


if __name__ == "__main__":
    print(analyze(replay()))
