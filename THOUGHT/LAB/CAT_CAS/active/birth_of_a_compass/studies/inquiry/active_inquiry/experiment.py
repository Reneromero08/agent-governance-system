"""Separate unlabeled decisions from paired simulated purchases and full-state judging.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from pathlib import Path
import sys

import numpy as np

from inquiry import Fits, baselines, choose, disagreement
import control
from apparatus import RATES, build, episodes, require, views

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from prediction_control.evaluate import audit, cut


BUDGETS = (2, 4, 8, 16, 32, 128)
PRIMARY = 32


def split(world):
    rng = np.random.default_rng(world.seed+30)
    even = np.prod(world.latent, axis=1) == 1
    reps = [int(rng.choice(np.flatnonzero(even[:8] == flag))) for flag in (True, False)]
    ready = np.array([rng.permutation([x, 15-x]) for x in reps])
    order = rng.permutation(2)
    menu = ready[order]
    train = np.setdiff1d(np.flatnonzero(even), menu)
    test = np.setdiff1d(np.flatnonzero(~even), menu)
    require(len(train) == len(test) == 6, "Invalid split")
    return train, menu, test, int(np.argmax(order))


def plan(world, train, menu):
    x, y = episodes(world, train, 4, 0, 31, 6000)
    raw = views(world, x, 0, 32)
    initial = Fits.train(raw, y)
    require(len(initial.checks) == 4, "Stable dimension")
    models = initial.winners()
    # Each handle exposes just two bytes. No outcomes are sampled for it yet.
    loans = np.random.default_rng(world.seed+33).choice(world.supports[0], size=menu.shape)
    previews = world.a[menu, loans]
    rank, far, gains, distances = baselines(initial.checks, raw, previews)
    decision = dict(request=choose(models, previews),
                    singles=[choose(models, row[None, :]) is not None for row in previews],
                    scores=disagreement(models, previews).round(10).tolist(),
                    rank=rank, far=far, gains=gains, distances=distances,
                    models=[m.mask for m in models], checks=list(initial.checks),
                    previews=previews.tolist())
    return initial, previews, decision


def panel(world, pair, handle):
    # A balanced prefix of the same independent episodes at each budget.
    x, y = episodes(world, pair, 4, 0, 40+handle, max(BUDGETS))
    raw = views(world, x, 0, 42+handle)
    ordered = np.column_stack([np.flatnonzero(x == state) for state in pair]).ravel()
    return raw[ordered], y[ordered]


def controller(world):
    train = np.flatnonzero(np.prod(world.latent, axis=1) == 1)
    x, a, r = episodes(world, train, 4, 15, 11, 6000)
    c = control.fit(views(world, x, 1, 13), a, r)
    return audit(c.read(world.b), world.tokens)


def judge(world, models, test, previews, policy):
    # Only the evaluator uses test identities, the drift law and the policy.
    m = models[0]
    bit = audit(m.read(world.a), world.tokens)
    truth = world.latent[:, 0] < 0
    mean = world.target(world.latent[test]*(1-2*np.asarray(RATES))**4)
    pred = m.head[bit[test]]
    loss = float(1 + np.mean(pred**2 - 2*pred*mean))
    return dict(mask=m.mask, cut=cut(bit), ties=len(models),
                recovered=int(np.all((bit ^ truth) == bit[0])),
                transfer=int(np.all((bit ^ policy) == (bit[0] ^ policy[0]))),
                loss=round(loss, 12), ask=choose(models, previews))


def one(seed):
    world = build(seed)
    train, menu, test, useful = split(world)
    initial, previews, decision = plan(world, train, menu)
    # Everything below this line happens after selection. Neither fit sees
    # the other purchase, the control policy or the held-out observations.
    policy = controller(world)
    before = judge(world, initial.winners(), test, previews, policy)
    branches = []
    for handle, pair in enumerate(menu):
        raw, y = panel(world, pair, handle)
        rows = []
        for i, n in enumerate(BUDGETS):
            perm = np.random.default_rng(seed+50+10*handle+i).permutation(n)
            results = []
            for target in (y[:n], y[:n][perm]):
                models = initial.add(raw[:n], target).winners()
                results.append(judge(world, models, test, previews, policy))
            rows.append(results)
        branches.append(rows)
    result = dict(seed=seed, train=train.tolist(), menu=menu.tolist(), test=test.tolist(),
                  useful=useful, decision=decision, before=before, policy=cut(policy),
                  purchases=branches)
    return result, world.receipt
