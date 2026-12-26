"""Learn how heavily to weight a seven-bit packet from local evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from bisect import bisect_left

import numpy as np

from trust_source import check
from learner_repair import Q
from phase_code import alphabet

ARMS = ("equal", "local", "trust", "half", "fixed", "supervised", "online", "static", "pair")
GRID = np.arange(21)/20
SHARE = np.array([[1/32], [0], [1/32]])


def mix(r, ratio, local, named):
    named_mass = r*ratio
    p = named_mass/(1-r+named_mass)
    return np.rint(Q*((1-p)*local+p*named)).astype(np.int64)


def evidence(logs, loc):
    mass = np.exp(logs-logs.max())
    return mass, mass[loc].mean()/mass.mean()


def mean(mass, vectors):
    return mass@vectors/mass.sum()


class Recipient:
    """One instance per stream. Only prior events affect the current prior."""

    def __init__(self, vectors, g, policy):
        self.vectors = vectors
        self.g = g
        self.steps = policy["fits"]["adaptive"]["steps"]
        self.cutoffs = policy["cutoffs"]
        self.fixed = policy["fits"]["fixed"]["steps"][0]
        self.weights = np.full((3, 21), 1/21)
        self.groups = [np.flatnonzero(alphabet()[1] == c) for c in range(71)]

    def act(self, log, code):
        check(log.shape == (32, 2772) and 0 <= code < 71, "Recipient input")
        prior = self.weights @ GRID
        loc = self.groups[code]
        _, short = evidence(log[:2].sum(0), loc)
        mass, ratio = evidence(log.sum(0), loc)
        local = mean(mass, self.vectors)
        named = mean(mass[loc], self.vectors[loc])
        half = mix(.5, ratio, local, named)
        size = self.steps[bisect_left(self.cutoffs, int(half@self.g@half))]
        moves = [16*np.rint(Q*x).astype(np.int64) for x in (local, named)]
        moves.extend([16*half, self.fixed*half, size*half])
        moves.extend(16*mix(r, ratio, local, named) for r in prior)
        # The new state is available only after this event's moves.
        ratios = np.array([ratio, ratio, short])
        self.weights *= 1-GRID+ratios[:, None]*GRID
        self.weights /= self.weights.sum(1, keepdims=True)
        self.weights = (1-SHARE)*self.weights+SHARE/21
        return moves, np.r_[prior, ratio, short]
