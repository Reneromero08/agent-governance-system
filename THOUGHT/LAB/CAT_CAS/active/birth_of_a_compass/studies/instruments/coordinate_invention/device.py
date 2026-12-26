"""Build anonymous packet sensors whose low-order marginals conceal the task sign.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B invent.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from synthesis import ALPHABET, REPEATS, WORDS, bits, pack, rank

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "autonomous_expansion"))
from range_world import (ALL, N, RATES, Channels, Tape, actuators, build, canonical,
                         classify, events, menu, plan, require, split)

COUNT, TRAIN, CHECK, VALIDATE = 96, 16384, 512, 2048
BRANCHES = ("base", "twin", "stress")
TAPS = tuple(sum(1 << b for b in group) for n in (1, 2, 3)
             for group in combinations(range(8), n))
PUBLIC = np.arange(ALPHABET, dtype=np.uint8)


def setup(i):
    if i not in range(COUNT):
        raise ValueError("Bad setup")
    seed = 6300000 + 1000*i
    w = build(seed)
    train, offers, rest, primary = split(w)
    training, _, _ = plan(w, train, offers)
    handles, preview, order, _ = menu(w, train, offers, rest, primary)
    groups = canonical(ALL[i % len(ALL)][j] for j in order)
    flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
    task = Channels(seed, groups, flips)
    fitted = classify(training.winners(), preview)
    info = dict(index=i, seed=seed, k=i % 8, delay=1+4*i+(i+i//8) % 4,
                degree=2+(i//8) % 2,
                valid=False, partition=groups)
    if fitted is None or sum(fitted[1]) != 2:
        return info, None, w.receipt
    axis, roles, _ = fitted
    handle = actuators(roles)[0]
    info.update(handle=handle, correct_roles=roles == tuple(int(j >= 4) for j in order))
    if RATES[w.perm[axis]] != 1/25:
        return info, None, w.receipt
    info.update(valid=True, axis=axis, start=handles[handle].tolist())
    return info, Tape(w, handles[handle], axis, int(task.phase[task.wires[handle]])), w.receipt


def affine(rng):
    while True:
        rows = rng.integers(1, 16, size=4).tolist()
        if rank(rows) == 4:
            break
    shift = int(rng.integers(16))
    return [shift ^ sum(((b & mask).bit_count() % 2) << j for j, mask in enumerate(rows))
            for b in range(16)]


def chart(seed, degree):
    """Map public packets to hidden shares and contexts. Only used by the apparatus."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(8).tolist()
    flips = int(rng.integers(256))
    mix = affine(rng)
    terms = [m for m in range(16) if m.bit_count() < degree and rng.integers(2)]
    terms.append(12 if degree == 2 else 14)
    hidden, truth, corner = [], [], []
    for x in WORDS:
        raw = flips ^ sum(((x >> pos) & 1) << j for j, pos in enumerate(order))
        a, b = raw & 15, mix[raw >> 4]
        g = sum((b & m) == m for m in terms) % 2
        truth.append((a.bit_count() % 2) ^ g)
        hidden.append(int((b & 3) == 3))
        corner.append(int(b == 15))
    h, f, point = map(pack, (hidden, truth, corner))
    return h, (f, f ^ h, f ^ point)


class Sensor:
    def __init__(self, hidden, truth):
        self.hidden, self.truth = hidden, truth
        self.region, self.sign = bits(hidden), bits(truth)
        self.pool = []
        for outside in range(2):
            table = np.stack([PUBLIC[(self.region == outside) & (self.sign == y)] for y in (0, 1)])
            require(table.shape == (2, 32 if outside else 96), "Bad emission counts")
            self.pool.append(table)

    def census(self):
        """Every projected pattern has equal multiplicity under the two signs."""
        checks = 0
        for mask in TAPS:
            for table in self.pool:
                a, b = np.sort(table & mask, axis=1)
                require(np.array_equal(a, b), "Projection leaks a sign")
                checks += 1
        return checks

    def emit(self, y, rng, mixed=False):
        y = np.asarray(y, dtype=np.uint8)
        idx = rng.integers(96, size=y.shape)
        familiar = self.pool[0][y, idx]
        if not mixed:
            return familiar
        outside = rng.integers(2, size=y.shape)
        return np.where(outside, self.pool[1][y, idx % 32], familiar)


class Lab:
    """Only expose observations. Keep signs, record keys and truth in the evaluator."""
    def __init__(self, info, tape):
        self.info, self.tape = info, tape
        self.seed = info["seed"]
        h, truths = chart(self.seed+60, info["degree"])
        self.sensors = [Sensor(h, f) for f in truths]
        self.projections = sum(sensor.census() for sensor in self.sensors)
        self.packet_loan = np.random.default_rng(self.seed+61)
        self.packet_count = 0
        self.pre, self.post, self.observations = sha256(), sha256(), sha256()
        self.randomness = set()

    def rng(self, offset):
        if offset in self.randomness or offset in self.tape.used:
            raise ValueError("Duplicate sensor key")
        self.randomness.add(offset)
        return np.random.default_rng(self.seed+offset)

    def read(self, values):
        """Use a dirty byte and a zero meter, then undo both registers."""
        loan = self.packet_loan.integers(256, size=values.shape, dtype=np.uint8)
        meter = np.zeros_like(loan)
        original = loan.tobytes()
        self.pre.update(original)
        loan ^= values
        meter ^= loan
        loan ^= values
        meter ^= loan
        observed = meter.copy()
        meter ^= loan
        loan ^= values
        meter ^= loan
        loan ^= values
        require(not meter.any() and loan.tobytes() == original and np.array_equal(observed, values),
                "Packet read or restoration failure")
        self.post.update(loan.tobytes())
        self.packet_count += observed.size
        self.observations.update(observed.tobytes())
        return observed

    def draw(self, offset, n, lag=1, width=2, active=False):
        require(n % width == 0, "Incomplete block")
        xs = self.tape.random(offset, n) if active else [0]*n
        ys = events(self.tape, offset+1, lag, width, n//width, False)
        route = self.info["k"] if active else 0
        stream = self.tape.read(route, xs, ys)
        return xs, np.fromiter((y for _, y in stream), np.uint8, count=n)

    def familiar(self, offset, count):
        _, y = self.draw(offset, 2*count)
        # Sharing the same index array is legitimate because every familiar
        # packet has exactly the same sign and ordering across all three banks.
        for s in self.sensors[1:]:
            require(np.array_equal(s.pool[0], self.sensors[0].pool[0]), "Twin leak")
        return self.read(self.sensors[0].emit(y, self.rng(offset+3))).reshape(-1, 2)

    def conditional(self, branch, offset, starts, sealed=False):
        sensor = self.sensors[branch]
        _, y = self.draw(offset, 2*len(starts), None if sealed else 1)
        # The fair common initial sign can be integrated out. The conditional
        # next sign at a requested packet is its sign XOR a fresh pair change.
        next_sign = sensor.sign[starts] ^ y[::2] ^ y[1::2]
        return self.read(sensor.emit(next_sign, self.rng(offset+3)))

    def buyer(self, branch):
        seen = set()
        def buy(x):
            if x in seen or not self.sensors[branch].region[x] or len(seen) >= 8:
                raise ValueError("Invalid purchase")
            slot = len(seen)
            seen.add(x)
            return self.conditional(branch, 120+50*branch+5*slot,
                                    np.full(REPEATS, x, dtype=np.uint8))
        return buy

    def validate(self, branch, used, sealed=False):
        offset = 300+20*branch+10*int(sealed)
        pool = [x for x in WORDS if self.sensors[branch].region[x] and x not in used]
        starts = self.rng(offset+4).choice(np.array(pool, dtype=np.uint8), size=VALIDATE)
        ends = self.conditional(branch, offset, starts, sealed)
        return np.column_stack((self.read(starts), ends))

    def receipt(self):
        require(self.pre.digest() == self.post.digest(), "Dirty loan not restored")
        require(self.tape.used.isdisjoint(self.randomness), "Random stream collision")
        return dict(**self.tape.receipt(), packet_bytes=self.packet_count,
                    pre=self.pre.hexdigest(), post=self.post.hexdigest(),
                    observations=self.observations.hexdigest())
