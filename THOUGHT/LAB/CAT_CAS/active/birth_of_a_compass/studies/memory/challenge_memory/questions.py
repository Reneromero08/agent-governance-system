"""Choose from public signs and previous paid answers. Replay without the hidden worlds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B questions.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import deque
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rule_recall"))
from slot import DEN, encode, frozen_policy, journal, library, player, seal
from CAT_CAS._lib.compass_replay import source_hashes

PAID, ACTIONS, COMMIT = (HERE / file for file in ("observations.jsonl", "actions.jsonl", "blind.json"))
POLICIES = ("uniform", "challenge", "split", "late")
WINDOW = 5
ALL = (1 << 96)-1


@lru_cache(maxsize=1)
def columns(x):
    """Each bit mask records the identities predicting a one at this site."""
    words = library.translations(x)
    return tuple(sum(1 << k for k, w in enumerate(words) if w >> j & 1) for j in range(16))


def propose(x, q, h, history):
    left = ALL
    for mask in history:
        left &= mask
    n = left.bit_count()
    order = [(q+d) % 16 for d in range(16)]
    ones = [(left & col).bit_count() for col in columns(x)]
    against = [n-t if col >> h & 1 else t for col, t in zip(columns(x), ones, strict=True)]
    return (n, max(order, key=against.__getitem__),
            max(order, key=lambda j: min(ones[j], n-ones[j])))


class Decision(NamedTuple):
    state: list
    site: int
    forecast: tuple
    parent: tuple


class Observer:
    def __init__(self, policy, table):
        self.policy = policy
        self.live = player(table)
        next(self.live)
        self.history = deque(maxlen=WINDOW)

    def choose(self, x, q):
        issue = self.live.send(x)
        if issue.run < 0:
            n, challenge, split = -1, q, q
        else:
            n, challenge, split = propose(x, q, issue.h, self.history)
        j = dict(uniform=q, challenge=challenge, split=split,
                 late=challenge if issue.active("recall") else q)[self.policy]
        return Decision(issue.log()+[n, challenge, split], j, issue.forecast("recall"), issue.parent)

    def update(self, x, decision, bit):
        j = decision.site
        if decision.state[2] >= 0:
            col = columns(x)[j]
            self.history.append(col if bit else ALL ^ col)
        self.live.send((j, bit))


def trajectories(release):
    """Request all sites before opening any answers, even in blind replay."""
    table = frozen_policy()
    for _ in range(64):
        people = [Observer(name, table) for _ in range(4) for name in POLICIES]
        for i in range(96):
            x, q, pay = next(release)
            if not 0 <= x < 1 << 48 or q not in range(16):
                raise ValueError("Bad public input")
            if i < 16:
                for person, bit in zip(people, pay([q]*16), strict=True):
                    person.live.send((x, q, bit))
            else:
                choices = [person.choose(x, q) for person in people]
                bits = pay([c.site for c in choices])
                for person, choice, bit in zip(people, choices, bits, strict=True):
                    person.update(x, choice, bit)
                yield choices
    if next(release, None) is not None:
        raise ValueError("Unexpected panel")


def stripped(raw):
    for line in raw.splitlines():
        x, q, pairs = json.loads(line)

        def pay(sites, pairs=pairs):
            if sites != [j for j, _ in pairs]:
                raise ValueError("Chosen sites differ from paid sites")
            if any(type(y) is not int or y not in (0, 1) for _, y in pairs):
                raise ValueError("Nonbinary measurement")
            return [y for _, y in pairs]

        yield x, q, pay


def commit(release):
    key = sha256()
    actions, issued = [], []
    for choices in trajectories(release):
        key.update(journal([p for c in choices for p in (c.forecast, c.parent)]))
        actions.append([c.state+[c.site] for c in choices])
        issued.append(choices)
    return key.hexdigest(), journal(actions), issued


def blind(write=False, expected=None):
    key, actions, issued = commit(stripped(PAID.read_bytes()))
    if expected is not None and (key, actions) != expected:
        raise ValueError("Redacted replay diverged from the online run")
    seal(ACTIONS, actions, write)
    sources = source_hashes(HERE, ("questions.py", "observations.jsonl", "actions.jsonl",
                            "../rule_recall/slot.py", "../adaptive_memory/retention.py",
                            "../adaptive_memory/policy.json", "../online_map/shrinkage.py"))
    seal(COMMIT, encode(dict(hashes=sources, commitment=key, panels=len(issued),
                            policies=POLICIES, forecasts_per_method=16*len(issued))), write)
    print("Blind forecast commitment", key, flush=True)
    return issued


if __name__ == "__main__":
    blind()
