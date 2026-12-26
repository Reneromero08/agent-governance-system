"""Linear latent dynamics and selection from calibration panels alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from dataclasses import dataclass
from itertools import product
from statistics import mean

import numpy as np

HORIZON = 32
READOUTS = ("ii", "ij", "ji", "jj")
HEADS = ("constant", "affine", "geometric")


@dataclass(frozen=True)
class Model:
    basis: np.ndarray
    transition: np.ndarray
    forecasts: np.ndarray

    def apply(self, x, lag):
        # Reuse powers of the fitted transition. No measured rollout is used.
        f = np.linalg.matrix_power(self.transition, lag)
        return np.asarray(x) @ self.basis @ f @ self.basis.T

    def series(self, question):
        i, j = question
        return self.forecasts[:, [i, i, j, j], [i, j, i, j]].T


def fit_model(before, after):
    """Shared orthogonal encoder, least-squares next-embedding predictor.

    Fit the encoder to the symmetric part of the empirical lagged cross
    moment. It orders directions by one-step autocorrelation and keeps all
    dimensions to prevent collapse. No cross-button basis is maintained.
    """
    x, y = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    moment = x.T @ y / len(x)
    _, basis = np.linalg.eigh((moment + moment.T) / 2)
    context = x @ basis
    target = y @ basis
    transition = np.linalg.lstsq(context, target, rcond=None)[0]
    latent = context
    forecasts = []
    for _ in range(HORIZON):
        latent = latent @ transition
        forecasts.append(x.T @ (latent @ basis.T) / len(x))
    # Remove numerical noise in exact ties before selecting a lag.
    return Model(basis, transition, np.round(forecasts, 10))


@dataclass(frozen=True)
class Rule:
    channel: int
    lag: int  # 0 = choose earliest strongest magnitude on this series
    direction: int

    def read(self, series):
        values = series[self.channel]
        index = self.lag - 1 if self.lag else int(np.argmax(np.abs(values)))
        return index + 1, float(values[index]) * self.direction

    def describe(self):
        return dict(ports=READOUTS[self.channel], direction=self.direction,
                    lag=self.lag or "first_max_abs")


def choice(values):
    a, b = values
    return int(a > b) - int(a < b)


@dataclass(frozen=True)
class Selector:
    rule: Rule
    # Anchors are (lag, lower-score mean reward, higher-score mean reward).
    anchors: tuple

    def predict(self, series):
        lag, score = self.rule.read(series)
        arm = 1 if score < 0 else 2
        left, right = self.anchors[0], self.anchors[-1]
        low, high = left[arm], right[arm]
        pooled = mean(a[arm] for a in self.anchors)
        if score == 0:
            pooled = mean(v for a in self.anchors for v in a[1:])
            low = high = pooled
        t = (lag-left[0]) / (right[0]-left[0]) if right[0] != left[0] else 0
        affine = min(1.0, max(0.0, low + (high-low)*t))
        geo = min(1.0, low * (high/low)**t) if low and high else affine
        return lag, score, (pooled, affine, geo)


def fit_rule(pairs, one_step=False):
    """Each training row holds two measured series and their empirical rewards."""
    def quality(rule):
        return sum(choice(rule.read(s)[1] for s in panels) * choice(rewards)
                   for panels, rewards in pairs)

    lags = [1] if one_step else range(HORIZON+1)
    rules = (Rule(c, lag, d) for lag, c, d in product(lags, range(4), (1, -1)))
    return max(rules, key=quality)


def train(pairs):
    rule = fit_rule(pairs)
    by_lag = {}
    for panels, rewards in pairs:
        for series, reward in zip(panels, rewards, strict=True):
            lag, score = rule.read(series)
            arms = by_lag.setdefault(lag, ([], []))
            arms[int(score > 0)].append(float(reward))
    anchors = tuple((lag, mean(lo), mean(hi)) for lag, (lo, hi) in sorted(by_lag.items()))
    return Selector(rule, anchors)
