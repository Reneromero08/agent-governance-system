"""Generate interleaved sign processes and coupled controls on borrowed phase registers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B timescale.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from observer_time import LOOKS, PARITY, predict

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "fresh_outcomes"))
from fresh_world import (ALL, N, Channels, actuators, build, canonical, classify, fresh_bits,
                         menu, pack, plan, require, response, split, unpack)
from apparatus import RATES


BALANCED, FOCUS, EXTRA, CONTROLS = 2048, (1, 2, 7, 100), 256, 512
COUNT = BALANCED + len(FOCUS)*EXTRA
LENGTH, HOLDOUT = max(LOOKS), 384
CHECKS = ("flat", "disconnected", "clock_fixed", "clock_random", "proxy", "outside")


def design(i):
    if not 0 <= i < COUNT:
        raise ValueError("World index out of range")
    return 2900000+200*i, i % 8, 1+(i//8) % 128 if i < BALANCED else FOCUS[(i-BALANCED)//EXTRA]


def interleave(seed, lag, n):
    rng = np.random.default_rng(seed)
    if lag is None:
        return rng.integers(2, size=n, dtype=np.uint8)
    if lag < 1:
        raise ValueError("Invalid delay")
    # One fair initial sign per lane. The array then contains independent
    # transition bits, accumulated along columns rather than across a row.
    changes = rng.integers(16, size=n, dtype=np.uint8)
    changes[:lag] = changes[:lag] % 2
    changes[lag:] = changes[lag:] == 0
    for t in range(lag, n, lag):
        changes[t:t+lag] ^= changes[t-lag:t-lag+min(lag, n-t)]
    return changes


def setup(i):
    seed, k, d = design(i)
    w = build(seed)
    train, offers, rest, primary = split(w)
    training, _, _ = plan(w, train, offers)
    handles, preview, order, _ = menu(w, train, offers, rest, primary)
    groups = canonical(ALL[i % len(ALL)][j] for j in order)
    flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
    task = Channels(seed, groups, flips)
    fitted = classify(training.winners(), preview)
    row = dict(index=i, seed=seed, k=k, d=d, valid=False, groups=groups)
    if fitted is None or sum(fitted[1]) != 2:
        return row, None, w.receipt
    axis, roles, _ = fitted
    handle = actuators(roles)[0]
    slow = RATES[w.perm[axis]] == 1/25
    row.update(handle=handle, axis=axis, slow=slow, correct_roles=roles == tuple(int(j >= 4) for j in order))
    if not slow:
        return row, None, w.receipt
    row.update(valid=True, pair=handles[handle].tolist())
    return row, Tape(w, handles[handle], axis, int(task.phase[task.wires[handle]])), w.receipt


class Tape:
    def __init__(self, w, pair, axis, phase):
        self.w, self.pair, self.axis = w, pair, axis
        self.start = bytes((phase, phase, phase ^ 1))
        self.banks = bytearray(self.start)
        self.used = set()
        self.reads = self.toggles = 0
        self.digest = sha256()

    def random(self, offset, n=LENGTH):
        if offset in self.used:
            raise ValueError("Reused random stream")
        self.used.add(offset)
        return np.random.default_rng(self.w.seed+offset).integers(8, size=n).tolist()

    def events(self, offset, d, n=LENGTH):
        if self.used.intersection({offset, offset+1}):
            raise ValueError("Reused event stream")
        self.used.update((offset, offset+1))
        raw = fresh_bits(self.w, self.pair, self.axis, offset, n)
        hidden = interleave(self.w.seed+offset+1, d, n)
        events = (raw ^ hidden).tolist()
        self.digest.update(bytes(events))
        return events

    def read(self, mask, xs, events, proxy=False):
        require(len(xs) == len(events), "Event count")
        target = int(proxy)
        route = tuple(target if mask & (1 << j) else 2 for j in range(3))
        trace = list(response(self.banks, route, target, xs, iter(events)))
        require(self.banks == self.start, "Phase drift")
        if proxy:
            require(0 not in route, "Decoy touches true task")
            live = tuple(0 if b == 1 else b for b in route)
            twin = list(response(bytearray(self.start), live, 0, xs, iter(events)))
            require(trace == twin, "Coupled twin differs")
        self.reads += len(trace)
        self.toggles += sum(x.bit_count() for x in xs)
        self.digest.update(pack(trace).encode("ascii"))
        return trace

    def training(self, k, d):
        return self.read(k, self.random(80), self.events(81, d))

    def validation(self, k, d, frozen):
        commands = self.random(85, HOLDOUT)
        guesses = predict(frozen, commands)
        return guesses, self.read(k, commands, self.events(86, d, HOLDOUT))

    def controls(self, k):
        yield "flat", self.read(k, self.random(90), self.events(91, None))
        yield "disconnected", self.read(0, self.random(95), self.events(96, 7))
        base = self.events(100, 7)
        cycle = [t % 8 for t in range(LENGTH)]
        clock = [v ^ PARITY[5][x] for v, x in zip(base, cycle, strict=True)]
        # Two policies in separate coupled worlds, same exogenous clock.
        yield "clock_fixed", self.read(0, cycle, clock)
        yield "clock_random", self.read(0, self.random(102), clock)
        yield "proxy", self.read(5, self.random(105), self.events(106, 7), proxy=True)
        yield "outside", self.read(k, self.random(110), self.events(111, 129))

    def receipt(self):
        return dict(before=sha256(self.start).hexdigest(), after=sha256(self.banks).hexdigest(),
                    reads=self.reads, toggles=self.toggles, events=self.digest.hexdigest(),
                    offsets=sorted(self.used))
