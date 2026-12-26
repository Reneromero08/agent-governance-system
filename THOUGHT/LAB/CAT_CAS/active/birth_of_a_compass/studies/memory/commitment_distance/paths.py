"""Reuse identical paid histories while keeping the archive and live forecasts separate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass, replace
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PRIOR = HOME.parent / "timing_inquiry"
sys.path.insert(0, str(PRIOR))
from timing import DEN, frozen_policy, journal, seal, source_hashes
from questions import ALL, columns, propose
from slot import EMPTY, Store, Face, align, encode, library, update, weight

TRAIN = (4, 5, 6, 8)
TEST = (3, 7, 9)
BASES = ("random", "split")
NEVER = 11
SCALE = DEN**2
WORLDS = ("return", "shift", "face", "shuffle")


def testing(r, k):
    return r >= k and k != NEVER


def require(test, message):
    if not test:
        raise ValueError(message)


@dataclass(frozen=True, eq=False, slots=True)
class State:
    posterior: tuple
    trust: tuple
    slot: Store
    evidence: tuple


@dataclass(frozen=True, slots=True)
class Draft:
    parent: tuple
    word: int
    h: int
    run: int
    left: int
    test: int
    split: int

    def query(self, path, q):
        base, k = path
        if testing(self.run, k):
            return self.test
        return q if base == "random" else self.split

    def record(self, site):
        return [self.h, self.run, self.left, self.test, self.split, site]

    def probability(self, threshold, site):
        return DEN*(self.word >> site & 1) if self.run >= threshold else self.parent[site]


def plan(state, rules, x, q, ref):
    current = rules.forecast("partial", state.posterior, ref)
    anchor = rules.words[ref]
    values = align(current.prediction, anchor)
    mean = sum(values)//16
    delta = tuple(v-mean for v in values)
    face = Face(anchor, mean, delta, sum(d*d for d in delta))
    parent = tuple(v if anchor >> j & 1 else DEN-v
                   for j, v in enumerate(face.predict(weight(state.trust))))
    store = state.slot
    run = store.validator.run if store.validator else -1
    h = store.rule
    options = propose(x, q, h, state.evidence) if run >= 0 else (-1, q, q)
    draft = Draft(parent, rules.words[h] if h >= 0 else -1, h, run, *options)
    return draft, current.weights, face


def advance(state, plan_data, rules, x, ref, j, y, table):
    d, refreshed, face = plan_data
    _, _, spread, gain, label = face.evidence(j, y)
    trust = update(state.trust, table[label], gain, spread)
    post = rules.update(refreshed, j, y, mode="partial", ref=ref)
    # A branch owns its own Store. Its Validator values are immutable.
    slot = replace(state.slot)
    slot.update(post, ref, weight(trust), x, j, y)
    history = state.evidence
    if d.run >= 0:
        col = columns(x)[j]
        history = (*history[-4:], col if y else ALL ^ col)
    return State(post, trust, slot, history)


def rollout(paths, panels):
    """Neither activation T nor actual forecasts feed back into the live tracker.

    On each panel equal histories share pure planning. The next history is
    keyed solely by the previous one and its own paid pair. Each path pays
    for its own observation, including paths with identical decisions.
    """
    table = frozen_policy()
    routes = tuple(paths)*4
    for _ in range(64):
        warm = library.BASE
        for _ in range(16):
            x, q, _, buy = next(panels)
            bits = buy([q]*len(routes))
            require(len(bits) == len(routes) and len(set(bits)) == 1, "Invalid warmup")
            warm = library.Rules(x).update(warm, q, bits[0])
        ref = library.reference(warm)
        initial = State(library.initialize("partial", warm), EMPTY, Store(), ())
        states = [initial]*len(routes)
        for _ in range(80):
            x, q, _, buy = next(panels)
            require(type(x) is int and 0 <= x < 1 << 48 and q in range(16), "Bad panel")
            rules = library.Rules(x)
            plans = {s: plan(s, rules, x, q, ref) for s in dict.fromkeys(states)}
            drafts = [plans[s][0] for s in states]
            sites = [d.query(path, q) for d, path in zip(drafts, routes, strict=True)]
            answers = buy(sites)
            reached, branches = {}, []
            for s, j, y in zip(states, sites, answers, strict=True):
                key = (s, j, y)
                if key not in reached:
                    reached[key] = advance(s, plans[s], rules, x, ref, j, y, table)
                branches.append(reached[key])
            states = branches
            yield drafts, sites
    require(next(panels, None) is None, "Extra panels")
