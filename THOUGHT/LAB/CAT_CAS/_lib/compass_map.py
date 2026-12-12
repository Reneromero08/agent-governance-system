"""FRAME: calibration. Exact map alignment and discounted history for replay."""
from dataclasses import dataclass
from math import lcm


# Sixteen times a billion keeps the mean of 16 rounded probabilities exact.
SCALE = 16 * 10**9
AREA = 16 * SCALE**2
UNIT = 65536
DENOM = UNIT * SCALE


def nearest(n, d):
    whole, remainder = divmod(n, d)
    return whole + (2 * remainder >= d)


def aligned(prediction, anchor):
    d = prediction.denominator
    return tuple(16 * nearest((n if anchor >> j & 1 else d - n) * 10**9, d)
                 for j, n in enumerate(prediction.numerators))


@dataclass(frozen=True, slots=True)
class History:
    """Exact gain and variance numerators over one shared denominator."""
    gain: int = 0
    variance: int = 0
    denominator: int = 1

    def weight(self):
        # Scale both terms by 16 to keep the 1/16 penalty exact.
        ridge = 16 * self.variance + self.denominator
        return min(UNIT, max(0, nearest(UNIT * (ridge + 16 * self.gain), 2 * ridge)))

    def add(self, paid, spread, retention):
        if not retention:
            return History(paid, spread, AREA)
        old = self.denominator * retention.denominator
        common = lcm(old, AREA)
        carry = retention.numerator * (common // old)
        unit = common // AREA
        return History(carry * self.gain + unit * paid, carry * self.variance + unit * spread, common)


def delay(correct):
    """First third consecutive forecast on the new side, censored at a switch."""
    return next((i for i in range(3, len(correct) + 1) if all(correct[i - 3:i])), None)
