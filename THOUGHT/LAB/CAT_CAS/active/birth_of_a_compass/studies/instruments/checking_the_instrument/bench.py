"""Generate paired simulated instruments and replay independent ordinary sign challenges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256

import numpy as np

from audit_policy import SCHEDULE, actuators, first_refusal, policy, surviving, verdict
from laboratory import (ALL, N, build, canonical, classify, controller, episodes, judge,
                        menu, ordinary, pack, plan, probes, require, select, split)


PASSIVE = ("pulse12", "noisy", "permuted")
TRACES = ("working", "disconnected", "unbounded", "common")


class Channels:
    """The high bit of one phase register per group sets its task reversal."""
    def __init__(self, seed, groups, signs):
        self.wires = np.array(groups)
        self.phase = np.random.default_rng(seed+70).integers(2, size=N, dtype=np.uint8)
        for i, channel in enumerate(groups):
            self.phase[channel] |= signs[i] << 1
        require(np.array_equal(signs, self.flips()), "Nonconstant group signs")

    def flips(self):
        return self.phase[self.wires] >> 1

    def challenge(self, picks, event, mask, connected=True):
        before = self.phase.tobytes()
        observed = []
        touched = 0
        for command in SCHEDULE:
            path = [self.wires[i] for i, on in zip(picks, command, strict=True) if on]
            if connected:
                for k in path:
                    self.phase[k] ^= 2
                    touched += 1
            # Reuse the same drift realization, changing only task orientation.
            observed.append(event ^ self.flips() ^ mask)
            if connected:
                for k in reversed(path):
                    self.phase[k] ^= 2
            require(before == self.phase.tobytes(), "Task phase restoration failed")
        require(touched == (8 if connected else 0), "Actuation count")
        return np.stack(observed, axis=1), dict(toggles=touched, pre=sha256(before).hexdigest(),
                                                post=sha256(self.phase.tobytes()).hexdigest())


def fixed_events(w, handles, axis):
    # Independent of the forecast votes (seeds 40..45). Opposite endpoints
    # with the same four-step drift have opposite target signs.
    frozen = []
    for i, pair in enumerate(handles):
        x, y = episodes(w, pair, 4, 0, 60+i, 4)
        frozen.append(y[np.flatnonzero(x == pair[0])[0], axis] < 0)
    return np.array(frozen, dtype=np.uint8)


def encode_trace(bits):
    return tuple(int(pack(row), 16) for row in bits)


def challenge_panels(seed, task, monitor, picks, event):
    mask = np.random.default_rng(seed+71).integers(2, size=N, dtype=np.uint8)
    positions = np.random.default_rng(seed+72).integers(9, size=N)
    bounded = (positions[:, None] == np.arange(8))
    independent = np.random.default_rng(seed+73).random((N, 8)) < .02
    direct, a = task.challenge(picks, event, mask)
    flat, b = task.challenge(picks, event, mask, connected=False)
    shared, c = monitor.challenge(picks, event, mask)
    return dict(working=encode_trace(direct ^ bounded),
                disconnected=encode_trace(flat ^ bounded),
                unbounded=encode_trace(direct ^ independent),
                common=encode_trace(shared ^ bounded)), [a, b, c]


def twin_check(w, groups, flips, handles, axis, first, picks, pulses, traces, votes):
    # In the twin the apparent grouping really controls the task. Rebuild
    # each observable separately with the same exogenous randomness.
    twin = Channels(w.seed, groups, flips)
    twin_pulses, receipt = probes(w.seed, groups, twin.flips())
    event = fixed_events(w, handles, axis)
    mask = np.random.default_rng(w.seed+71).integers(2, size=N, dtype=np.uint8)
    pos = np.random.default_rng(w.seed+72).integers(9, size=N)
    raw, log = twin.challenge(picks, event, mask)
    other = encode_trace(raw ^ (pos[:, None] == np.arange(8)))
    require(np.array_equal(twin_pulses["pulse12"], pulses), "Twin pulses")
    require(other == traces["common"], "Twin challenge")
    require(ordinary(w, handles, twin.flips(), axis, first) == votes, "Twin votes")
    return receipt, log


def one(index):
    seed = 1810000 + 100*index
    w = build(seed)
    train, offers, rest, primary = split(w)
    training, _, _ = plan(w, train, offers)
    models = training.winners()
    handles, preview, order, test = menu(w, train, offers, rest, primary)
    partition = ALL[index % len(ALL)]
    groups = canonical(partition[i] for i in order)
    flips = np.random.default_rng(seed+50).integers(2, size=N, dtype=np.uint8)[list(groups)]
    roles = tuple(int(i >= 4) for i in order)
    row = dict(seed=seed, groups=groups, roles=roles, mixed=select(groups, roles) is not None,
               flips=flips.tolist(), handles=handles.tolist(), test=test.tolist(), preview=preview.tolist())
    setup = classify(models, preview)
    if setup is None or sum(setup[1]) != 2:
        row.update(valid=False)
        return row, [w.receipt]
    axis, learned, first = setup
    picks = actuators(learned)
    task = Channels(seed, groups, flips)
    # Only the evaluator constructs the two possible worlds. Their actual
    # orientations may coincide even when their response to a new action differs.
    divided = canonical(zip(groups, roles))
    require(select(divided, roles) is None, "Invalid pure twin")
    monitor = Channels(seed, divided, flips)
    original, a = probes(seed, groups, task.flips())
    split_panel, b = probes(seed, divided, monitor.flips())
    panels = {name: original[name] for name in PASSIVE}
    panels["split"] = split_panel["pulse12"]
    traces, logs = challenge_panels(seed, task, monitor, picks, fixed_events(w, handles, axis))
    votes = ordinary(w, handles, task.flips(), axis, first)
    twins = twin_check(w, divided, flips, handles, axis, first, picks, panels["split"], traces, votes)

    audits = {}
    for name, trace in traces.items():
        family = surviving(learned, trace)
        audits[name] = (*verdict(family, learned), len(family), groups in family)
    direct = lambda: traces["working"]
    results = {}
    for name, pulse in panels.items():
        results[name] = dict(stop=first_refusal(pulse, learned)[0],
                             passive=policy(learned, pulse, None, votes, "passive"),
                             full=policy(learned, pulse, direct, None, "full"),
                             trigger=policy(learned, pulse, direct, votes, "trigger"))
    common = policy(learned, panels["split"], lambda: traces["common"], None, "full")
    alone = policy(learned, None, direct, votes, "alone")

    # No controller, true groups or loss information enters the policies.
    policy_cut = controller(w)
    scores = []
    for m in models:
        s = judge(w, (m,), test, preview, policy_cut)
        scores.append((s["recovered"], s["transfer"], s["loss"]))
    row.update(valid=True, axis=axis, learned=learned, divided=divided, scores=scores,
               pulses={k: [pack(r) for r in p] for k, p in panels.items()},
               traces=traces, audits=audits, alone=alone, common=common,
               streams=[pack(s) for s in votes], outcomes=results)
    return row, [w.receipt, a, b, *logs, *twins]
