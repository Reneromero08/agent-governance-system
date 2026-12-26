"""Generate private episodes and audit both channels of the borrowed phase tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "independent_instruments"))
from worlds import RATES, STATES, Tape, coordinates, linear_map, paired, require


def signs(codes):
    return 1 - 2 * ((np.asarray(codes, dtype=np.int64)[..., None] >> np.arange(4)) & 1)


def active(mask):
    return signs(mask) < 0


def sensors(seed, latent):
    """Cache all possible readings once, then restrict which rows can enter each fit."""
    ra, rb = (np.random.default_rng(seed+i) for i in (1, 2))
    masks = [i for i in range(256) if (i >> 4) and (i & 15)]
    binary = linear_map(ra, masks, 8) ^ ra.integers(256, dtype=np.uint8)
    mixing = rb.normal(size=(8, 8))
    while np.linalg.cond(mixing) > 20:
        mixing = rb.normal(size=(8, 8))
    x, loan = np.indices((16, 16))
    phase = (1 - signs(loan)).astype(np.uint8)
    meter = np.zeros_like(phase)

    def snapshot():
        return x.tobytes() + phase.tobytes() + meter.tobytes()

    before = snapshot()
    phase ^= 2
    meter ^= phase
    observed = meter >> 1
    disturbed = observed @ np.array([1, 2, 4, 8])
    require(np.all(disturbed == (loan ^ 15)), "Failed disturbance")
    a = binary[16*x + disturbed]
    b = np.concatenate((latent[x], 1.-2.*observed), axis=2) @ mixing
    meter ^= phase
    phase ^= 2
    require(before == snapshot(), "Loan or meter not restored")
    require(np.all(np.bitwise_or.reduce(a ^ a[:, :1], axis=1) == 255), "Fixed binary tap")
    require(np.all(np.ptp(b, axis=1) > 1e-9), "Fixed real tap")
    classes = sorted({paired(i, 4) for i in STATES})
    old = Tape(4, dict(zip(classes, ra.permutation(8).tolist(), strict=True)))
    tokens = tuple(old.read(i, STATES, "evaluation") for i in STATES)
    receipt = dict(pre=sha256(before).hexdigest(), post=sha256(snapshot()).hexdigest(),
                   phase_rows=x.size, original=old.receipt())
    return a, b, tokens, receipt


@dataclass(frozen=True)
class World:
    seed: int
    latent: np.ndarray
    goal: np.ndarray
    perm: np.ndarray
    polarity: np.ndarray
    a: np.ndarray
    b: np.ndarray
    tokens: tuple
    receipt: dict
    supports: tuple

    def target(self, future):
        return future[:, self.perm] * self.polarity

    def split(self, design):
        if design == "random":
            held = np.random.default_rng(self.seed+7).choice(8, 2, replace=False)
            test = sorted([*held, *(15-held)])
            train = sorted(set(STATES) - set(test))
        else:
            require(design in ("even", "anchor"), "Unknown starting design")
            even = np.prod(self.latent, axis=1) == 1
            first = int(np.random.default_rng(self.seed+8).choice(np.flatnonzero(~even)[:4]))
            anchor = [first, 15-first]
            test = sorted(set(np.flatnonzero(~even)) - set(anchor))
            train = sorted([*np.flatnonzero(even), *(anchor if design == "anchor" else [])])
        return np.array(train), np.array(test)


def build(seed):
    z = signs(coordinates(seed, 1))
    goal = np.random.default_rng(seed+3).choice([-1, 1], size=4)
    rg = np.random.default_rng(seed+4)
    supports = tuple(np.random.default_rng(seed+i).integers(16) ^ np.array([0, 1, 2, 4, 8])
                     for i in (5, 6))
    return World(seed, z, goal, rg.permutation(4), rg.choice([-1, 1], size=4),
                 *sensors(seed, z), supports)


def views(world, x, channel, offset):
    gen = np.random.default_rng(world.seed + offset)
    first = gen.integers(5, size=len(x))
    second = (first + gen.integers(1, 5, size=len(x))) % 5
    settings = world.supports[channel][np.column_stack((first, second))]
    require(len(np.unique(settings)) == 5 and np.all(settings[:, 0] != settings[:, 1]),
            "Missing repeat information")
    return (world.a, world.b)[channel][x[:, None], settings]


def episodes(world, train, horizon, actuator, offset, n):
    """Actuator 0 denotes passive prediction. Paired horizons share drift prefixes."""
    rng = np.random.default_rng(world.seed + offset)
    require(n % (2*len(train)) == 0, "Uneven sampling")
    x = np.tile(train, n // len(train))
    actions = np.ones(n, dtype=int)
    if actuator:
        actions[:n//2] = -1
    idx = rng.permutation(n)
    x, actions = x[idx], actions[idx]
    future = world.latent[x] * np.where(active(actuator), actions[:, None], 1)
    for _ in range(horizon):
        future *= np.where(rng.random((n, 4)) < RATES, -1, 1)
    if not actuator:
        return x, world.target(future)
    return x, actions, .5 + (future @ world.goal) / 8
