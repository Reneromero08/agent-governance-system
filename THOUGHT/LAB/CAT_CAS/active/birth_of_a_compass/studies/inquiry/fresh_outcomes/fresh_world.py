"""Generate new task futures and restore only the temporarily toggled phase registers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fresh.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from observer_fresh import BUDGETS, Decision, predict_changes

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "independent_routes"))
from routing import TASK, admissible, cost, search
from bench import (ALL, N, Channels, actuators, build, canonical, classify, episodes, menu, plan,
                   require, split)


STREAMS = ("steady", "drifting", "flat", "clock_fixed", "clock_random", "disconnected", "proxy")
INFORMATIVE = ("steady", "drifting")
HORIZON = max(BUDGETS)
EVAL_N = 64
PROXY = 5


def response(phase, route, receiver, commands, events):
    """Every command consumes its own event. A schedule cannot revisit an earlier event."""
    saved = bytes(phase)
    paths = [tuple(route[i] for i in range(3) if x & (1 << i)) for x in range(8)]
    for x in commands:
        bit = next(events)
        path = paths[x]
        for target in path:
            phase[target] ^= 2
        y = bit ^ (phase[receiver] >> 1)
        for target in reversed(path):
            phase[target] ^= 2
        require(phase == saved, "Switch restoration failed")
        yield x, y


def pack(history):
    # One nibble per read, earliest first. High bit is the outcome.
    return "".join(format(x | (y << 3), "x") for x, y in history)


def unpack(trace):
    return [(int(c, 16) & 7, int(c, 16) >> 3) for c in trace]


def latent(seed, kind, size):
    rng = np.random.default_rng(seed)
    if kind == "drifting":
        changes = (rng.random(size) < 1/16).astype(np.uint8)
        changes[0] = rng.integers(2)
        return np.bitwise_xor.accumulate(changes)
    if kind == "flat":
        return rng.integers(2, size=size, dtype=np.uint8)
    if kind.startswith("clock"):
        return np.array([(i & PROXY).bit_count() % 2 for i in range(size)], dtype=np.uint8)
    return np.zeros(size, dtype=np.uint8)


def fresh_bits(w, pair, axis, offset, n):
    # Disjoint simulator seeds for different panels. An episode always
    # advances through four fresh drift draws from the same chosen start.
    start, future = episodes(w, pair, 4, 0, offset, n*2)
    bits = (future[start == pair[0], axis] < 0).astype(np.uint8)
    require(bits.size == n, "Unbalanced starts")
    return bits


class Bench:
    def __init__(self, w, pair, axis, base):
        self.w, self.pair, self.axis = w, pair, axis
        self.initial = bytes([base, base, base ^ 1])
        self.registers = bytearray(self.initial)
        self.events = set()
        self.toggles = self.reads = 0
        self.clock = sha256()

    def panel(self, kind, offset, commands, mask, forecast_only=False):
        require(offset not in self.events, "Attempted future reuse")
        self.events.add(offset)
        commands = list(commands)
        n = len(commands)
        size = n + n % 2
        raw = fresh_bits(self.w, self.pair, self.axis, offset, size)[:n]
        signs = latent(self.w.seed+offset+20, kind, n)
        events = (raw ^ signs).tolist()
        receiver = int(kind == "proxy")
        path = tuple(receiver if mask & (1 << i) else 2 for i in range(3))
        reads = list(response(self.registers, path, receiver, commands, iter(events)))
        if receiver:
            # A coupled alternative world, never a second sample for the policy.
            require(0 not in path, "Task was reached during redirection")
            twin = tuple(0 if j == receiver else j for j in path)
            alternative = list(response(bytearray(self.initial), twin, 0, commands, iter(events)))
            require(reads == alternative, "Redirected and working displays differ")
        require(self.registers == self.initial, "Panel not restored")
        self.reads += n
        self.toggles += sum(x.bit_count() for x in commands)
        self.clock.update(bytes([offset, receiver, int(forecast_only)]))
        self.clock.update(bytes(events))
        self.clock.update(bytes(x | (y << 3) for x, y in reads))
        return reads

    def receipt(self):
        return dict(pre=sha256(self.initial).hexdigest(), post=sha256(self.registers).hexdigest(),
                    event_hash=self.clock.hexdigest(), reads=self.reads, toggles=self.toggles,
                    offsets=sorted(self.events), sensor=self.w.receipt)


def selected_mask(name, actual):
    if name.startswith("clock") or name == "disconnected":
        return 0
    return PROXY if name == "proxy" else actual


def one(index):
    seed = 2410000 + 100*index
    w = build(seed)
    train, offers, rest, primary = split(w)
    training, _, _ = plan(w, train, offers)
    handles, preview, order, _ = menu(w, train, offers, rest, primary)
    groups = canonical(ALL[index % len(ALL)][i] for i in order)
    flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
    task = Channels(seed, groups, flips)
    roles = tuple(int(i >= 4) for i in order)
    mask = index % 8
    row = dict(seed=seed, groups=groups, roles=roles, truth=mask, valid=False)
    setup = classify(training.winners(), preview)
    if setup is None or sum(setup[1]) != 2:
        return row, dict(sensor=w.receipt)
    axis, learned, _ = setup
    handle = actuators(learned)[0]
    bench = Bench(w, handles[handle], axis, int(task.phase[task.wires[handle]]))
    row.update(valid=True, learned=learned, handle=handle, pair=handles[handle].tolist(),
               axis=axis, panels={}, old={}, validation={})

    # The command generator is independent of orientation and task noise.
    random = np.random.default_rng(seed+51).integers(8, size=HORIZON).tolist()
    for i, name in enumerate(STREAMS):
        commands = [t % 8 for t in range(HORIZON)] if name == "clock_fixed" else random
        reads = bench.panel(name, 55+i, commands, selected_mask(name, mask))
        row["panels"][name] = pack(reads)

    schedule, _ = search()
    for i, name in enumerate(INFORMATIVE):
        old = bench.panel(name, 62+i, schedule, mask)
        raw = sum(y << t for t, (_, y) in enumerate(old))
        candidates = admissible(schedule, raw)
        require(len(candidates) == 1, "Prior decoder invalid")
        row["old"][name] = pack(old)
    return row, bench


def validate(row, bench, frozen):
    # Use separate futures after the decision and never return them to assess().
    for i, name in enumerate(INFORMATIVE):
        commands = np.random.default_rng(row["seed"]+52+i).integers(8, size=EVAL_N).tolist()
        guess = frozen[name].mask
        prediction = predict_changes(guess, commands) if guess is not None else None
        stream = bench.panel(name, 64+i, commands, row["truth"], forecast_only=True)
        row["validation"][name] = (pack(stream), prediction)
    return bench.receipt()


def prior(panel):
    readings = unpack(panel)
    commands = tuple(x for x, _ in readings)
    raw = sum(y << i for i, (_, y) in enumerate(readings))
    choice, = admissible(commands, raw)
    return Decision(choice, cost(commands, TASK), len(commands), "identified")
