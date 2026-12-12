"""Select map weight before the independent site and its agreement bit arrive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B online.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass

# Alignment to the reference sign makes the mean a probability of agreement.
BILLION = 10**9
T = 16*BILLION
UNIT = 65536
AREA = 16*T*T
FIXED = dict(mean=0, quarter=UNIT//4, half=UNIT//2, three_quarters=3*UNIT//4, full=UNIT)
METHODS = (*FIXED, "online", "cumulative", "variance", "rate")


def nearest(n, d):
    return (2*n+d)//(2*d)


def clipped(n, d):
    return nearest(UNIT * min(d, max(0, n)), d)


def align(prediction, reference):
    d = prediction.denominator
    return tuple(16*nearest(BILLION*(n if reference >> j & 1 else d-n), d)
                 for j, n in enumerate(prediction.numerators))


@dataclass(frozen=True)
class Memory:
    # Actual gain and variance totals use the common denominator z*AREA.
    g: int = 0
    v: int = 0
    z: int = 1

    def weight(self):
        ridge = self.v + self.z*(AREA//16)
        return clipped(ridge+self.g, 2*ridge)

    def next(self, gain, spread, discount=True):
        if discount:
            z = 4*self.z
            return Memory(3*self.g + z*gain, 3*self.v + z*spread, z)
        if self.z != 1:
            raise ValueError("Expected cumulative memory")
        return Memory(self.g+gain, self.v+spread)


@dataclass(frozen=True)
class Choice:
    mean: int
    delta: tuple
    spread: int
    weights: dict
    predictions: dict

    def evidence(self, j, hit):
        if j not in range(16) or hit not in (0, 1):
            raise ValueError("Exactly one decoded comparison is required")
        residual = self.mean-hit*T
        return 16*(residual**2-(residual+self.delta[j])**2)


def choose(local, rate, memory, cumulative):
    # Site, time, regime and unobserved labels are absent from this interface.
    if len(local) != 16 or len(rate) != 16 or sum(local) % 16:
        raise ValueError("Expected two aligned fixed-point predictions")
    mean = sum(local)//16
    delta = tuple(n-mean for n in local)
    spread = sum(d*d for d in delta)
    weights = dict(**FIXED, online=memory.weight(), cumulative=cumulative.weight(),
                   variance=clipped(4*spread, AREA))
    predictions = {key: tuple(UNIT*mean + w*d for d in delta) for key, w in weights.items()}
    predictions["rate"] = tuple(UNIT*p for p in rate)
    return Choice(mean, delta, spread, weights, predictions)


def advance(choice, memory, cumulative, j, hit):
    gain = choice.evidence(j, hit)
    return memory.next(gain, choice.spread), cumulative.next(gain, choice.spread, False), gain
