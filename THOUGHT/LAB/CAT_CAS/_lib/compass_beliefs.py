"""Exact Compass forecasts for three public faces and one paid observation.

FRAME: calibration. The predictor takes public measurements and past weights.
Site selection, hidden answers and scoring stay with the experiment.
"""
from dataclasses import dataclass


SITES = range(16)
SIGNED = 96
BASE = (1,) * SIGNED + (32,)
ODDS = tuple(range(1, 32, 2))
MODES = ("current", "partial", "decoy", "rate", "keep", "fair")
PRIORS = {
    "current": BASE,
    "partial": (1,) * SIGNED + (2,) * 16,
    "decoy": (1,) * SIGNED + (2,) * 16,
    "rate": (8,) * 16,
}


def vote(ones):
    if not 0 <= ones <= 256:
        raise ValueError("Expected a count in 0..256")
    return 0 if ones <= 112 else 1 if ones >= 144 else None


def visible(counts):
    if len(counts) != 48:
        raise ValueError("Expected three public faces")
    bits = tuple(map(vote, counts))
    if None in bits:
        return None
    return sum(bit << j for j, bit in enumerate(bits))


def translations(observed):
    if observed is None or not 0 <= observed < 1 << 48:
        raise ValueError("Missing or invalid public measurement")
    words = []
    for offset in (0, 16, 32):
        face = observed >> offset
        for shift in SITES:
            word = sum(((face >> (j ^ shift)) & 1) << j for j in SITES)
            words.extend((word, word ^ 65535))
    return tuple(words)


@dataclass(frozen=True)
class Forecast:
    numerators: tuple
    denominator: int

    def dispute(self):
        return min(SITES, key=lambda j: abs(2 * self.numerators[j] - self.denominator))


@dataclass(frozen=True)
class Decision:
    prediction: Forecast
    weights: tuple


def reference(warm):
    if len(warm) != len(BASE):
        raise ValueError("Expected signed weights and one fallback")
    return max(range(SIGNED), key=warm.__getitem__)


def initialize(mode, warm):
    if len(warm) != len(BASE):
        raise ValueError("Expected signed weights and one fallback")
    if mode == "current":
        return warm
    if mode in ("fair", "keep"):
        return ()
    if mode == "rate":
        return (1,) * len(ODDS)
    if mode not in ("partial", "decoy") or warm[-1] % len(ODDS):
        raise ValueError("Invalid mode or indivisible fallback")
    return warm[:-1] + (warm[-1] // len(ODDS),) * len(ODDS)


def mix(weights, prior=BASE):
    """Refresh 1/32 of the distribution, preserving exact integer ties."""
    total = sum(weights)
    return tuple(31 * 128 * w + total * b for w, b in zip(weights, prior, strict=True))


def _anchor(mode, ref):
    if ref not in range(SIGNED):
        raise ValueError("Invalid signed reference")
    return (ref + 32) % SIGNED if mode == "decoy" else ref


class Rules:
    """One sensor's signed copies, reused across all arms and hypotheses."""

    def __init__(self, observed):
        self.words = translations(observed)
        self.positive = tuple(tuple(h for h, word in enumerate(self.words) if (word >> j) & 1)
                              for j in SITES)

    def _mass(self, weights):
        return tuple(sum(weights[h] for h in indices) for indices in self.positive)

    def predict(self, weights, answered=None):
        """Predict with a balanced fallback before or after one site was read."""
        if len(weights) != len(BASE) or answered not in (None, 0, 1):
            raise ValueError("Invalid current belief state")
        yes, width = (1, 2) if answered is None else (8 - answered, 15)
        nums = tuple(width * n + yes * weights[-1] for n in self._mass(weights))
        return Forecast(nums, width * sum(weights))

    def forecast(self, mode, weights, ref):
        if mode not in MODES:
            raise ValueError("Unknown forecast mode")
        if mode == "fair":
            return Decision(Forecast((1,) * 16, 2), ())
        word = self.words[_anchor(mode, ref)]
        if mode == "keep":
            return Decision(Forecast(tuple((word >> j) & 1 for j in SITES), 1), ())
        before = mix(weights, PRIORS[mode])
        if mode == "current":
            return Decision(self.predict(before), before)
        grid = before[-16:]
        agree = sum(n * w for n, w in zip(ODDS, grid, strict=True))
        disagree = 32 * sum(grid) - agree
        mass = (0,) * 16 if mode == "rate" else self._mass(before)
        nums = tuple(32 * n + (agree if (word >> j) & 1 else disagree) for j, n in enumerate(mass))
        return Decision(Forecast(nums, 32 * sum(before)), before)

    def update(self, weights, site, answer, *, mode="current", ref=None):
        """Pass unrefreshed weights during warmup and Decision.weights afterward."""
        if site not in SITES or answer not in (0, 1):
            raise ValueError("Expected one decoded observation")
        if mode in ("fair", "keep"):
            return ()
        if mode not in PRIORS or len(weights) != len(PRIORS[mode]):
            raise ValueError("Invalid belief state")
        active = () if mode == "rate" else weights[:SIGNED]
        signed = tuple(w * (127 if ((self.words[h] >> site) & 1) == answer else 1)
                       for h, w in enumerate(active))
        if mode == "current":
            return signed + (64 * weights[-1],)
        hit = ((self.words[_anchor(mode, ref)] >> site) & 1) == answer
        grid = tuple(4 * (n if hit else 32 - n) * w
                     for n, w in zip(ODDS, weights[-16:], strict=True))
        return signed + grid
