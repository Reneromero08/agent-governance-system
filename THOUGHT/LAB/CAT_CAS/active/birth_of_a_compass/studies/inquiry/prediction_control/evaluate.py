"""Fit without aligned episodes, then compare frozen bits and fresh two-entry readouts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import numpy as np

import control
import forecast
from apparatus import RATES, active, episodes, require, views


def learn(world, train, h, actuator, shuffle):
    xp, y = episodes(world, train, h, 0, 10, 6000)
    xc, a, r = episodes(world, train, h, actuator, 11, 6000)
    if shuffle:
        order = np.random.default_rng(world.seed+14).permutation(len(xc))
        a, r = a[order], r[order]
    p = forecast.fit(views(world, xp, 0, 12), y)
    c = control.fit(views(world, xc, 1, 13), a, r)
    return p, c


def expected(world, h, actuator):
    drift = world.latent * (1-2*np.asarray(RATES))**h
    signed = drift * world.goal
    swing = signed[:, active(actuator)].sum(axis=1)/8
    fixed = .5 + signed[:, ~active(actuator)].sum(axis=1)/8
    return world.target(drift), fixed, swing


def calibration(world, train, h, actuator, pbit, cbit):
    """The evaluator joins by physical start after both independent fits are frozen."""
    xp, y = episodes(world, train, h, 0, 20, 1200)
    xc, a, r = episodes(world, train, h, actuator, 21, 1200)
    for bit in (pbit, cbit):
        forecast_head = np.stack([y[bit[xp] == b].mean(axis=0) for b in (0, 1)])
        contrast = a * (2*r - 1)
        policy = np.array([1 if contrast[bit[xc] == b].sum() >= 0 else -1 for b in (0, 1)])
        yield forecast_head, policy


def score_tasks(world, train, test, h, actuator, p, pbit, cbit):
    mu, fixed, swing = expected(world, h, actuator)

    def loss(pred):
        return float(1 + np.mean(pred**2 - 2*pred*mu[test]))

    def value(action):
        return float(np.mean(fixed[test] + action*swing[test]))

    (pp, pc), (cp, cc) = calibration(world, train, h, actuator, pbit, cbit)
    u, v = pbit[test], cbit[test]
    require(abs(value(1)-.5) < 1e-12 and abs(value(-1)-.5) < 1e-12, "Unbalanced test")
    own_loss, cross_loss = loss(pp[u]), loss(cp[v])
    own_reward, cross_reward = value(cc[v]), value(pc[u])
    return dict(p_native=loss(p.head[u]), p_self=own_loss, p_cross=cross_loss,
                p_cost=cross_loss-own_loss, p_gain=1-cross_loss,
                c_native=value(2*v-1), c_self=own_reward, c_cross=cross_reward,
                c_cost=own_reward-cross_reward, c_gain=cross_reward-.5,
                c_best=value(np.sign(swing[test])))


def cut(bit):
    return int(bit @ (1 << np.arange(len(bit))))


def audit(bit, tokens):
    require(np.all(bit == bit[:, :1]), "Loan-sensitive bit")
    require(len(set(zip(tokens, bit[:, 0].tolist(), strict=True))) == 16, "Ambiguous opposite")
    return bit[:, 0].astype(int)


def one(world, h, actuator=15, design="random", shuffle=False):
    train, test = world.split(design)
    p, c = learn(world, train, h, actuator, shuffle)
    require(len(p.checks) == c.dimension == 4, "Invariant dimension changed")
    u = audit(p.read(world.a), world.tokens)
    v = audit(c.read(world.b), world.tokens)
    # Set polarity once from training. In a training tie use the first training start.
    flip = (u ^ v)[train]
    reverse = int(2*flip.sum() > len(flip) or
                  (2*flip.sum() == len(flip) and flip[0]))
    errors = (u ^ v) ^ reverse
    _, _, swing = expected(world, h, actuator)
    task = score_tasks(world, train, test, h, actuator, p, u, v)
    if not errors.any():
        require(task["p_cost"] == task["c_cost"] == 0, "Unequal scores for equal cuts")
    return dict(seed=world.seed, train=train.tolist(), test=test.tolist(),
                p=cut(u), c=cut(v), flip=reverse, p_ties=p.ties,
                slow=int(np.all(world.latent[:, 0]*(1-2*u) == 1-2*u[0])),
                optimal=int(np.array_equal(v, swing > 0)),
                train_agree=int(not errors[train].any()), agree=int(not errors.any()),
                test_errors=int(errors[test].sum()),
                reversed_on_test=int(errors[test].all() and not errors[train].any()),
                **{k: round(val, 12) for k, val in task.items()})
