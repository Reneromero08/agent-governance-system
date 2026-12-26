"""Freeze three offers and generate paired feedback, keeping evaluation out of the decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import replace
from hashlib import sha256

import numpy as np

from calibration import LIMIT, ROLES, select
from trials import build, controller, judge, monitor, panel, plan, read_votes, require, split


def prepare(w, train, offers):
    training, preview, decision = plan(w, train, offers)
    models, q = training.winners(), decision["request"]
    spec = None if q is None else monitor(models, preview[q])
    if spec is None:
        return None
    axis, qsign = spec
    # Pair membership is public. Hide physical identities from the selector.
    order = np.random.default_rng(w.seed+34)
    familiar = np.array([order.permutation([x, 15-x]) for x in train if x < 8])
    order.shuffle(familiar)
    loans = np.random.default_rng(w.seed+35).choice(w.supports[0], size=familiar.shape)
    shown = w.a[familiar, loans]
    refs = select(models, axis, shown, preview[1-q])
    if refs is None:
        return None
    idx, fsign, dsign = refs
    return models, dict(axis=axis, signs=[fsign, dsign, qsign], handles=[4, 1-q, q],
                        pairs=[familiar[idx].tolist(), offers[1-q].tolist(), offers[q].tolist()],
                        previews=[shown[idx].tolist(), preview[1-q].tolist(), preview[q].tolist()],
                        masks=[m.mask for m in models], checks=list(training.checks))


def encode_panel(y, axis, first):
    votes = sum(v << i for i, v in enumerate(read_votes(y, axis, first)))
    return f"{votes:032x}"


def generate(w, layout):
    records, data = {}, {}
    for j, role in enumerate(ROLES):
        pair = np.array(layout["pairs"][j])
        raw, y = panel(w, pair, layout["handles"][j])
        require(len(y) == LIMIT and all(np.isin(raw[i::2], w.a[x]).all()
                for i, x in enumerate(pair)), "Endpoint order")
        perm = np.random.default_rng(w.seed+75+j).permutation(LIMIT)
        swapped = y[np.arange(LIMIT) ^ 1]
        records[role] = [encode_panel(t, layout["axis"], layout["signs"][j])
                         for t in (y, swapped, y[perm])]
        data[role] = (raw, y, swapped)
    return records, data


def equivalent_transcript(w, train, offers, test, layout, data):
    """Compare a Q-only reversal with honest responses from an admissible partner."""
    other = w.latent.copy()
    other[np.prod(other, axis=1) == -1] *= -1
    twin = replace(w, latent=other, b=None, tokens=(), goal=None)
    require(np.array_equal(other[train], w.latent[train]) and
            np.array_equal(other[test], -w.latent[test]), "Not opposite test answers")
    rival, copy = prepare(twin, train, offers)
    require(copy == layout, "Different reference or forecast choice")
    signature = sha256()
    for j, role in enumerate(ROLES):
        pair = np.array(layout["pairs"][j])
        raw, original, swapped = data[role]
        inputs, honest = panel(twin, pair, layout["handles"][j])
        require(np.array_equal(raw, inputs), "Starting bytes changed")
        if role == "Q":
            # Swapping independent noise draws preserves their joint law.
            starts = np.resize(pair, LIMIT)
            current = twin.target(other[starts])
            noise = honest * current
            require(np.array_equal(noise, original*w.target(w.latent[starts])), "Noise mismatch")
            honest = current * noise[np.arange(LIMIT) ^ 1]
        require(np.array_equal(honest, swapped if role == "Q" else original),
                "Distinguishable response vectors")
        signature.update(honest.astype(np.int8).tobytes())
    return rival, signature.hexdigest()


def one(seed):
    w = build(seed)
    train, offers, test, useful = split(w)
    setup = prepare(w, train, offers)
    row = dict(seed=seed, train=train.tolist(), test=test.tolist(), streams={})
    if setup is None:
        return row, w.receipt
    models, layout = setup
    streams, data = generate(w, layout)
    c = controller(w)
    scores = []
    for model in models:
        s = judge(w, (model,), test, np.array(layout["previews"]), c)
        scores.append([s["recovered"], s["transfer"], s["loss"]])
    rival, signature = equivalent_transcript(w, train, offers, test, layout, data)
    require(all(np.array_equal(m.head, r.head) for m, r in zip(models, rival, strict=True)),
            "Fitted forecasts changed")
    correct = [i for i, s in enumerate(scores) if s[0]]
    truths = w.target(w.latent[np.array(layout["pairs"])[:, 0]])[:, layout["axis"]]
    aligned = (len(correct) == 1 and layout["handles"][2] == useful and
               w.perm[layout["axis"]] == 0 and
               np.array_equal(truths, np.array(layout["signs"])*[1, 1, (-1)**correct[0]]))
    row.update(layout=layout, streams=streams, scores=scores, aligned=bool(aligned),
               twin_digest=signature)
    return row, w.receipt
