"""Pair anonymous routes with independently mutable registers and a task output.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256

import numpy as np

from routing import ALL_FACES, LOCAL, intervene
from bench import (ALL, N, Channels, actuators, build, canonical, classify, controller,
                   encode_trace, fixed_events, judge, menu, ordinary, pack, plan, require,
                   select, split)
from audit_policy import SCHEDULE


def wires(layout):
    """Index zero is the task bank inside the simulator only."""
    numbers = {layout[3]: 0}
    return tuple(numbers.setdefault(g, len(numbers)) for g in layout)


def state(banks):
    return b"".join(b.phase.tobytes() for b in banks)


def shift(bank, port):
    bank.phase[bank.wires[port]] ^= 2


def read_routes(banks, path, port, frozen, commands):
    """No predicted response pattern is used by the instrument."""
    before = state(banks)
    observed = [0]*4
    count = 0
    for tick, cmd in enumerate(commands):
        targets = [banks[path[i]] for i in LOCAL if cmd & (1 << i)]
        for bank in targets:
            shift(bank, port)
            count += 1
        for i in ALL_FACES:
            bank = banks[path[i]]
            sign = int(bank.phase[bank.wires[port]]) >> 1
            observed[i] |= (sign ^ int(frozen)) << tick
        for bank in reversed(targets):
            shift(bank, port)
        require(state(banks) == before, "Probe failed to restore a register")
    return tuple(observed), count


def read_check(first, second, picks, event, mask, errors):
    # The first selected route's display reads the six channels. Each
    # command acts through its own plug, even when the routes differ.
    banks = (first, second)
    saved = state(banks)
    rows = []
    for cmd in SCHEDULE:
        for i in (0, 1):
            if cmd[i]:
                shift(banks[i], picks[i])
        rows.append(event ^ first.flips() ^ mask)
        for i in (1, 0):
            if cmd[i]:
                shift(banks[i], picks[i])
        require(state(banks) == saved, "Check failed to restore a register")
    return encode_trace(np.stack(rows, axis=1) ^ errors)


def corrupt(raw, salt, bits):
    return tuple(x ^ s ^ noise for x, s, noise in zip(raw, salt, bits, strict=True))


class Trial:
    """Materialize matched evaluator panels and charge only the samples a policy requests."""
    def __init__(self, index, commands):
        seed = 2110000 + 100*index
        self.commands = commands
        self.w = build(seed)
        train, offers, rest, primary = split(self.w)
        training, _, _ = plan(self.w, train, offers)
        models = training.winners()
        handles, preview, order, test = menu(self.w, train, offers, rest, primary)
        self.handles = handles
        base = ALL[index % len(ALL)]
        groups = canonical(base[i] for i in order)
        roles = tuple(int(i >= 4) for i in order)
        divided = canonical(zip(groups, roles))
        flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
        self.mixed = select(groups, roles) is not None
        self.banks = [Channels(seed, groups, flips)] + [
            Channels(seed+i, divided, flips) for i in (1, 2, 3)]
        self.before = state(self.banks)
        self.count = 0
        self.checks = {}
        self.row = dict(seed=seed, groups=groups, divided=divided, roles=roles,
                        handles=handles.tolist(), test=test.tolist(), preview=preview.tolist(),
                        flips=flips.tolist(), mixed=self.mixed, valid=False)
        setup = classify(models, preview)
        self.valid = setup is not None and sum(setup[1]) == 2
        if not self.valid:
            return
        self.axis, self.learned, self.first = setup
        self.picks = actuators(self.learned)
        self.votes = ordinary(self.w, handles, self.banks[0].flips(), self.axis, self.first)
        self.event = fixed_events(self.w, handles, self.axis)
        self.mask = np.random.default_rng(seed+71).integers(2, size=N, dtype=np.uint8)
        pos = np.random.default_rng(seed+72).integers(9, size=N)
        self.check_errors = pos[:, None] == np.arange(8)
        self.salt, self.bounded, self.stress = [], [], []
        for offset in (80, 81):
            rng = np.random.default_rng(seed+offset)
            n = len(commands)
            self.salt.append(tuple(int(k)*(2**n-1) for k in rng.integers(2, size=4)))
            self.bounded.append(tuple(1 << int(k) if k < n else 0 for k in rng.integers(n+1, size=4)))
            self.stress.append(encode_trace(rng.random((4, n)) < .02))
        control = controller(self.w)
        self.scores = []
        for m in models:
            score = judge(self.w, (m,), test, preview, control)
            self.scores.append((score["recovered"], score["transfer"], score["loss"]))
        self.row.update(valid=True, learned=self.learned, axis=self.axis, scores=self.scores,
                        votes=[pack(s) for s in self.votes])

    def probe(self, path, slot):
        port = self.picks[slot]
        raw, used = read_routes(self.banks, path, port, self.event[port], self.commands)
        self.count += used
        return (corrupt(raw, self.salt[slot], self.bounded[slot]),
                corrupt(raw, self.salt[slot], self.stress[slot]))

    def check(self, path_a, path_b, picked):
        # Memoize identical physical panels within a world for paired scoring.
        # The observer still pays every time it uses a panel.
        a, b = path_a[picked[0]], path_b[picked[1]]
        if (a, b) not in self.checks:
            trace = read_check(self.banks[a], self.banks[b], self.picks,
                               self.event, self.mask, self.check_errors)
            self.checks[a, b] = trace, intervene(self.learned, trace)
            self.count += 8
        return self.checks[a, b]

    def twin(self):
        # All controls point to a decoy. The allegedly ordinary display
        # is routed there too. Now rebuild with a genuine split task.
        path = (1, 1, 1, 1)
        bad, _ = self.probe(path, 0)
        trace, decision = self.check(path, path, (0, 0))
        twin = Channels(self.w.seed, self.row["divided"], self.banks[0].flips())
        slot = self.picks[0]
        same, used = read_routes([twin], (0, 0, 0, 0), slot, self.event[slot], self.commands)
        other = corrupt(same, self.salt[0], self.bounded[0])
        second = read_check(twin, twin, self.picks, self.event, self.mask, self.check_errors)
        votes = ordinary(self.w, self.handles, twin.flips(), self.axis, self.first)
        require(other == bad and second == trace and votes == self.votes, "Distinct twin evidence")
        self.count += used + 8
        return bad, decision

    def finish(self):
        after = state(self.banks)
        require(self.before == after, "Different terminal state")
        self.row["checks"] = [[a, b, tr, result] for (a, b), (tr, result) in self.checks.items()]
        return self.row, dict(sensor=self.w.receipt, toggles=self.count,
                              pre=sha256(self.before).hexdigest(), post=sha256(after).hexdigest())
