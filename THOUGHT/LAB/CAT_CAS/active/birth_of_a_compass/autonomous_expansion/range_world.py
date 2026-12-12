"""Generate fresh timed events, paired policies and restarted challenge blocks on the Lab tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B expand.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from range_policy import LOOKS, POLICIES, PARITY, View, blocks, decide, price, verify_candidate

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "hidden_timescale"))
from time_world import (ALL, N, RATES, Channels, Tape, actuators, build, canonical, classify,
                        fresh_bits, menu, pack, plan, require, response, split, unpack)


COUNT = 1024
PANELS = ("near", "middle", "far", "flat")
CHANGING = frozenset(np.random.default_rng(41999).permutation(COUNT)[:COUNT//2].tolist())


def setup(i):
    if i not in range(COUNT):
        raise ValueError("Bad setup")
    seed = 4100000 + 1000*i
    w = build(seed)
    train, offers, rest, primary = split(w)
    training, _, _ = plan(w, train, offers)
    handles, preview, order, _ = menu(w, train, offers, rest, primary)
    groups = canonical(ALL[i % len(ALL)][j] for j in order)
    flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
    task = Channels(seed, groups, flips)
    fitted = classify(training.winners(), preview)
    info = dict(index=i, seed=seed, k=i % 8, base=1+i//8, changing=i in CHANGING,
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


def signs(seed, d, width, count, changing):
    """Each row begins with a new bank of independently fair signs."""
    raw = np.random.default_rng(seed).integers(32, size=(count, width), dtype=np.uint8)
    if d is None:
        return (raw & 1).ravel()
    if d < 1:
        raise ValueError("Invalid period")
    limit = 1+2*((np.arange(width)//64) % 2) if changing else 2
    changes = (raw < limit).astype(np.uint8)
    changes[:, :d] = raw[:, :d] & 1
    full = np.zeros((count, (width+d-1)//d, d), dtype=np.uint8)
    full.reshape(count, -1)[:, :width] = changes
    np.bitwise_xor.accumulate(full, axis=1, out=full)
    return full.reshape(count, -1)[:, :width].ravel()


def events(tape, offset, d, width, count, changing, twin=False):
    if tape.used.intersection((offset, offset+1)):
        raise ValueError("Event reuse")
    tape.used.update((offset, offset+1))
    raw = fresh_bits(tape.w, tape.pair, tape.axis, offset, width*count)
    seed = tape.w.seed+offset+1
    latent = signs(seed, d, width, count, changing)
    if twin:
        other = signs(seed, 1536, width, count, changing)
        require(np.array_equal(other, latent), "Flat and late initial signs disagree")
    tape.digest.update(latent.tobytes())
    tape.digest.update(raw.tobytes())
    return (raw ^ latent).tolist()


def audit_offset(index, band, attempt, h, j):
    """Separate streams even for policies challenging different guesses at a look."""
    return 10000000+100000*index+20000*band+10000*attempt+24*(j-1)+3*h


class Panel:
    def __init__(self, meta, tape, band):
        self.i, self.k = meta["index"], meta["k"]
        self.d = meta["base"]+128*band if band < 3 else None
        self.changing = meta["changing"]
        self.band, self.tape = band, tape
        self.views, self.checks, self.audit_hash = {}, {}, {}
        base = 100+10*band
        xs = tape.random(base, LOOKS[-1])
        ys = events(tape, base+1, self.d, LOOKS[-1], 1, self.changing, twin=self.d is None)
        self.trace = tape.read(self.k, xs, ys)
        if self.d is None:
            route = tuple(0 if self.k & (1 << j) else 2 for j in range(3))
            twin = list(response(bytearray(tape.start), route, 0, xs, iter(ys)))
            require(twin == self.trace, "Matched discovery records differ")

    def buy(self, n):
        if n not in LOOKS:
            raise ValueError("Unpriced view")
        if n not in self.views:
            self.views[n] = View(self.trace[:n])
        return self.views[n]

    def challenge(self, attempt, proposal):
        h, j = proposal
        if attempt not in (0, 1) or not 1 <= j <= 384 or h not in range(8):
            raise ValueError("Invalid challenge")
        key = (attempt, h, j)
        if key not in self.checks:
            offset = audit_offset(self.i, self.band, *key)
            xs = self.tape.random(offset, 2*j*blocks(j))
            ys = events(self.tape, offset+1, self.d, 2*j, blocks(j), self.changing)
            trace = self.tape.read(self.k, xs, ys)
            self.checks[key] = verify_candidate(proposal, trace)
            self.audit_hash[str(key)] = sha256(pack(trace).encode("ascii")).hexdigest()
        return self.checks[key]

    def validation(self, choice):
        if choice is None:
            return None
        h, j = choice
        base = 200+10*self.band
        xs = self.tape.random(base, 512)
        predictions = {lag: [PARITY[h][xs[t] ^ xs[t+lag]] for t in range(128)]
                       for lag in (j, 1)}
        ys = events(self.tape, base+1, self.d, 512, 1, self.changing)
        trace = self.tape.read(self.k, xs, ys)
        correct = {lag: sum(p == (trace[t][1] ^ trace[t+lag][1])
                            for t, p in enumerate(guesses)) for lag, guesses in predictions.items()}
        return dict(chosen=correct[j], one=correct[1], pairs=128, cost=price(trace),
                    sha256=sha256(pack(trace).encode("ascii")).hexdigest())

    def measure(self):
        calls = {name: decide(name, self.buy, self.challenge) for name in POLICIES}
        validation = self.validation(calls["adaptive"]["choice"])
        return dict(policies=calls, validation=validation, audit_sha256=self.audit_hash,
                    discovery_sha256=sha256(pack(self.trace).encode("ascii")).hexdigest())
