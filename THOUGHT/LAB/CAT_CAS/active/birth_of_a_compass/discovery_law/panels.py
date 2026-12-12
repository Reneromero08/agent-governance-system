"""Raw reversible observations and independently generated calibration feedback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from independent import act, count, group, inverse, replies, votes
from observer import fit_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from birth_of_a_distinction.world import Audit, inverse_route


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cycle_pair(n, rng):
    order = rng.sample(range(n), n)
    a = [0]*n
    for src, dst in zip(order, order[1:] + order[:1], strict=True):
        a[src] = rng.choice((-1, 1)) * (dst+1)
    b = a.copy()
    p = rng.randrange(n)
    b[p] *= -1
    pair = [tuple(a), tuple(b)]
    rng.shuffle(pair)
    return tuple(pair), tuple(order[:3])


def inputs(n):
    return tuple(tuple((-1)**((row & col).bit_count()) for col in range(1, n+1))
                 for row in range(1 << n.bit_length()))


def repeated(a, lag):
    """A straight-line program via doubling and concatenation, expanded for Audit."""
    if lag < 1:
        raise ValueError("Empty sensor sequence")
    program, power = (), (a,)
    while lag:
        if lag & 1:
            program += power
        lag >>= 1
        if lag:
            power = power + power
    return program


def measure(audit, word, x):
    """Borrow the dirty phase cell separately for every port and starting phase."""
    out = []
    for port in range(len(x)):
        ports = list(range(1, len(x)+1))
        ports[0], ports[port] = ports[port], ports[0]
        forward = (*word, tuple(ports), "U", "V", "u")
        backward = (*map(inverse_route, word), tuple(ports), "u", "v", "U")
        answers = set()
        for dirty in range(4):
            tape = bytearray([1, *(v % 4 for v in x), dirty])
            answers.add(audit.observe(tape, forward, backward))
        require(len(answers) == 1 and answers <= {-1, 1}, "Unstable reading")
        out.append(answers.pop())
    return tuple(out)


class Bench:
    def __init__(self):
        self.audit = Audit()
        self.cost = Counter()
        self.phases = Counter()

    def read(self, category, word, x):
        y = measure(self.audit, word, x)
        self.cost[category] += 4*len(x)
        self.phases[category] += 8*len(x)*(len(word)+4)
        return y

    def calibrate(self, a):
        x = inputs(len(a))
        y = tuple(self.read("calibration", (a,), state) for state in x)
        return fit_model(x, y)

    def check(self, a, model, lag, rng):
        n = len(a)
        while True:
            x = tuple(rng.choice((-1, 1)) for _ in range(n))
            if x not in inputs(n):
                break
        for k, name in ((1, "one_step"), (lag, "program")):
            y = self.read(name, repeated(a, k), x)
            err = max(abs(y - model.apply(x, k)))
            require(err < 1e-8, (name, k, err))
        # A repeated route measured in receiver coordinates is invariant
        # under global frame reversal, despite opposite absolute answers.
        m = tuple(p*rng.choice((-1, 1)) for p in rng.sample(range(1, n+1), n))
        opposite = tuple(-p for p in m)
        b, c = (act(inverse(f), act(a, f)) for f in (m, opposite))
        require(b == c and act(m, x)[0] != act(opposite, x)[0], "Broken sign symmetry")
        left = self.read("receiver", repeated(b, lag), x)
        right = self.read("receiver", repeated(c, lag), x)
        require(left == right, "Changed a receiver reply under global reversal")
        return "same" if x == y else "negative" if x == tuple(-v for v in y) else "other"

    def receipt(self):
        a = self.audit
        require(a.calls == a.disturbed == sum(self.cost.values()), "Undisturbed trial")
        require(a.moves == sum(self.phases.values()), "Wrong step count")
        require(a.pre.digest() == a.post.digest(), "Tape restoration failed")
        return dict(trials=dict(self.cost), moves=dict(self.phases), disturbed=a.disturbed,
                    pre_sha256=a.pre.hexdigest(), post_sha256=a.post.hexdigest())


@lru_cache(None)
def population(n):
    frames = group(n)
    return frames, list(map(inverse, frames))


def feedback(route, pair):
    frames, backs = population(len(route))
    ballots = list(votes(frames, (1,)*len(route), [pair]))
    return count([replies(route, frames, backs)], ballots, 1)[0]
