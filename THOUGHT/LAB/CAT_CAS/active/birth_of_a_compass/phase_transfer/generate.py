"""Generate public continuations from a received state and compare against raw hidden paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from math import prod
from random import Random

from basis import (BOXES, EDGES, HOME, check, decision, encode, read, seal, solve, source_hashes)
from book import atlas
from incidence import compose, coordinates, register
from rays import NULL, device
from relay import experiments, receive

PLAN = {"GENERATION.md": "d8de2eefdc7acd261ebbeccc9ffa473a966d987eaf35c35fee5b19810a921f56"}
DEPTH, FRAME_ID = 3, 17


def mass(state):
    return sum(1 << n for n in state if n != NULL)


def branches(db, t, state, available):
    ref, pulses, _ = device(tuple(EDGES))
    rule = db.choices(t, state) if available else 0
    for e, edge in enumerate(EDGES):
        if rule >> e & 1:
            for v in edge:
                # The public edge plus the purchased endpoint is one
                # raw event. Apply this to the state BEFORE this edge.
                nxt = tuple(n if v in w else NULL for n, w in zip(state, BOXES))
                if mass(nxt):
                    yield (e, v), nxt, False
        else:
            # Parity of the angular increment, measured against the
            # local reference. No amplitude or latent box is sampled.
            ray = pulses[e]
            nxt = tuple(NULL if min(n, k) < 0 else n+(k-ray[ref])%2
                        for n, k in zip(state, ray))
            if mass(nxt):
                yield (e, NULL), nxt, available


def generate(db, t, state, available, depth=DEPTH):
    law = {}

    def visit(clock, current, unspent, trail):
        if len(trail) == depth:
            check(trail not in law, "Overlapping public paths")
            law[trail] = mass(current)
            return
        cost = 0
        for event, later, keep in branches(db, clock, current, unspent):
            cost += mass(later)
            visit(clock+1, later, keep, trail+(event,))
        check(cost == 12*mass(current), "Mass lost on a branch")

    visit(t, state, available, ())
    return law


def sample(db, t, state, available, depth, ticket):
    check(0 <= ticket < mass(state)*12**depth, "Ticket outside the law")
    if not depth:
        return ()
    for event, later, keep in branches(db, t, state, available):
        width = mass(later)*12**(depth-1)
        if ticket < width:
            return (event,)+sample(db, t+1, later, keep, depth-1, ticket)
        ticket -= width
    raise AssertionError("No child")


def reference(prefix, active, p):
    # The evaluator uses physical labels and the literal full-history
    # policy. It alone can loop over the possible true boxes.
    s = solve()
    expected = Counter()
    events = 0

    @cache
    def purchase(edges):
        if active:
            for j, e in enumerate(edges):
                if decision(s, prefix+edges[:j], e):
                    return j
        return NULL

    for box in BOXES:
        paths = prod(sum(x in box for x in EDGES[e]) for e in prefix)
        if not paths:
            continue
        raw = []
        for x in box:
            for axis in (1, 2, 4):
                y = x ^ axis
                physical = EDGES.index(tuple(sorted((x, y))))
                local = EDGES.index(tuple(sorted((p[x], p[y]))))
                raw.append((physical, local, p[x]))
        for trail in product(raw, repeat=DEPTH):
            buy = purchase(tuple(f for f, e, v in trail))
            key = tuple((e, v if j == buy else NULL) for j, (f, e, v) in enumerate(trail))
            expected[key] += paths
            events += 1
    return expected, events


def run(write=False):
    check(source_hashes(HOME, PLAN) == PLAN, "Changed plan")
    db = atlas()
    a, b, _, _, rigs, _, _ = register()
    vb, _, phi, _ = rigs[FRAME_ID]
    p = compose(vb, coordinates(b, vb[0]))
    rng, report = Random(792312), []
    msgs = read("relay.json")["experiments"]
    for i, (h, _) in enumerate(experiments()):
        t = len(h)
        packet = bytes.fromhex(msgs[i]["packet"])
        state = receive(db, t, packet, a, b, phi, vb[0])
        modes = []
        for active in (False, True):
            law = generate(db, t, state, active)
            count = sum(law.values())
            check(count == mass(state)*12**DEPTH, "Incorrect denominator")
            ticket = rng.randrange(count)
            draw = sample(db, t, state, active, DEPTH, ticket)
            expected, events = reference(h, active, p)
            check(law == dict(expected), "Wrong probability or extra/missing transcript")
            check(sum(v for k, v in law.items() if k < draw) <= ticket
                  < sum(v for k, v in law.items() if k <= draw), "Bad inverse sample")
            row = dict(active=active, public_paths=len(law), raw_trails=events,
                       denominator=count, sample=draw, ticket=ticket,
                       digest=sha256(encode(sorted(law.items()))).hexdigest())
            if not active:
                # A fresh box each time forces independent draws.
                # Compare repeat probabilities without rounding.
                first, doubles = [0]*12, [0]*12
                for trail, weight in law.items():
                    e = trail[0][0]
                    first[e] += weight
                    if trail[1][0] == e:
                        doubles[e] += weight
                row["redraw_errors"] = sum(a*a != count*b for a, b in zip(first, doubles))
                check(row["redraw_errors"] > 0, "No redraw control")
            modes.append(row)
        report.append(modes)
    rec = dict(hashes=source_hashes(HOME, [*PLAN, "relay.json", "generate.py"]),
               depth=DEPTH, frame=FRAME_ID, comparisons=report,
               public=sum(m["public_paths"] for modes in report for m in modes),
               raw=sum(m["raw_trails"] for modes in report for m in modes))
    seal("generation.json", rec, write)
    print("Generated public paths", rec["public"], "literal trials", rec["raw"])
    return rec
