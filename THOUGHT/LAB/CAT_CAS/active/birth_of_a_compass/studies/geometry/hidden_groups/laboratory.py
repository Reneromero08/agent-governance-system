"""Blind handles, paid phase measurements, and a separate evaluator of the hidden maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256

import numpy as np

from observer import ALL, N, LIMIT, canonical, classify, compatible, infer, purchase, select
from trials import build, controller, judge, plan, read_votes, require, split
from apparatus import episodes


TICKS = 12
METHODS = ("pulse12", "pulse8", "pulse4", "oracle", "assume", "independent", "permuted", "noisy")


def menu(w, train, offers, rest, primary):
    # Canonical order exists only here. Hide it and re-randomize the endpoints.
    rng = np.random.default_rng(w.seed+34)
    second = int(rng.choice(rest[rest < 8]))
    pairs = [[int(x), 15-int(x)] for x in train if x < 8]
    pairs += [offers[1-primary], offers[primary], [second, 15-second]]
    order = rng.permutation(N)
    handles = np.stack([rng.permutation(pairs[i]) for i in order])
    held = np.setdiff1d(rest, [second, 15-second])
    loans = np.random.default_rng(w.seed+35).choice(w.supports[0], size=handles.shape)
    return handles, w.a[handles, loans], order, held


def phase_meter(rng, signal):
    """Use phase differences to read a binary pulse, then reverse the operations."""
    phase = rng.integers(0, 4, size=signal.shape, dtype=np.int16)
    meter = np.ones_like(phase)
    delta = 1-2*signal.astype(np.int16)
    initial = phase.copy()
    start = phase.tobytes() + meter.tobytes()
    meter = (meter + phase) % 4
    phase = (phase + delta) % 4
    require(np.all(phase != initial), "Undisturbed phase")
    meter = (meter - phase) % 4
    measured = (meter // 2).astype(np.uint8)
    require(np.array_equal(meter, 2*signal), "Invalid phase response")
    meter = (meter + phase) % 4
    phase = (phase - delta) % 4
    meter = (meter - phase) % 4
    end = phase.tobytes() + meter.tobytes()
    require(start == end, "Pulse restoration failed")
    return measured, dict(cells=phase.size, pre=sha256(start).hexdigest(),
                          post=sha256(end).hexdigest())


def probes(seed, groups, flips):
    # No state, role, forecast or task label enters this auxiliary instrument.
    offset = np.random.default_rng(seed+51).integers(2, size=(N, 1), dtype=np.uint8)
    constant = offset ^ flips[:, None]
    source = np.random.default_rng(seed+52).integers(2, size=(N, TICKS), dtype=np.uint8)
    shared = source[list(groups)] ^ constant
    independent = np.random.default_rng(seed+53).integers(2, size=shared.shape,
                                                           dtype=np.uint8) ^ constant
    measured, receipt = phase_meter(np.random.default_rng(seed+54),
                                     np.stack((shared, independent)))
    authentic, separate = measured
    rewired = np.random.default_rng(seed+55).permutation(N)
    errors = np.random.default_rng(seed+56).random(authentic.shape) < .02
    return dict(pulse12=authentic, pulse8=authentic[:, :8], pulse4=authentic[:, :4],
                independent=separate, permuted=authentic[rewired], noisy=authentic ^ errors,
                assume=authentic[:, :0]), receipt


def ordinary(w, handles, flips, axis, first):
    streams = []
    for i, pair in enumerate(handles):
        x, y = episodes(w, pair, 4, 0, 40+i, LIMIT)
        idx = np.column_stack([np.flatnonzero(x == s) for s in pair]).ravel()
        targets = y[idx[np.arange(LIMIT) ^ int(flips[i])]]
        streams.append(tuple(read_votes(targets, axis, first[i])))
    return streams


def pack(bits):
    return format(sum(int(b) << i for i, b in enumerate(bits)), "x")


def one(index):
    seed = 1610000 + 100*index
    w = build(seed)
    train, offers, rest, primary = split(w)
    training, _, _ = plan(w, train, offers)
    models = training.winners()
    handles, preview, order, test = menu(w, train, offers, rest, primary)
    partition = ALL[index % len(ALL)]
    groups = canonical(partition[i] for i in order)
    flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
    roles = tuple(int(i >= 4) for i in order)
    solvable = select(groups, roles) is not None
    panels, receipt = probes(seed, groups, flips)
    row = dict(seed=seed, groups=groups, roles=roles, solvable=solvable, flips=flips.tolist(),
               handles=handles.tolist(), test=test.tolist(), preview=preview.tolist(),
               pulses={k: [pack(r) for r in p] for k, p in panels.items() if p.shape[1] == TICKS})
    setup = classify(models, preview)
    if setup is None:
        row.update(valid=False, outcomes={k: [None, 0, "setup", None, None, 0] for k in METHODS})
        return row, (w.receipt, receipt)
    axis, learned, first = setup
    # Freeze the estimated maps and selected pairs before obtaining task outcomes.
    choices = {}
    for key in METHODS:
        if key == "oracle":
            estimate, paid, size = groups, 0, 1
        else:
            estimate, paid = infer(panels[key]), panels[key].size
            family = compatible(estimate)
            require(estimate in family, "Coarsest partition missing")
            size = len(family)
        choices[key] = (estimate, select(estimate, learned), paid, size)
    streams = ordinary(w, handles, flips, axis, first)
    outcomes = {}
    for key, (estimate, link, paid, size) in choices.items():
        answer, cost, why = purchase(link, streams, paid)
        require(cost <= LIMIT, "Over budget")
        outcomes[key] = [answer, cost, why, estimate, link, size]
    policy = controller(w)
    scores = []
    for m in models:
        s = judge(w, (m,), test, preview, policy)
        scores.append((s["recovered"], s["transfer"], s["loss"]))
    row.update(valid=True, axis=axis, learned=learned, masks=[m.mask for m in models],
               checks=models[0].checks, first=first.tolist(), streams=[pack(s) for s in streams],
               scores=scores, outcomes=outcomes)
    return row, (w.receipt, receipt)
