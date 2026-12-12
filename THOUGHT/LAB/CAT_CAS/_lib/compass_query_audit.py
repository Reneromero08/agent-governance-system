"""Independent reconstruction of one-question Compass histories.

FRAME: calibration. Preserve the compatible family, including ties and empty
intersections. Only the public view and past answers enter a decision.
No experiment or predictor imports.
"""
from dataclasses import dataclass
from functools import reduce
from hashlib import sha256
import json
from operator import xor

import numpy as np


SITES = range(16)
RULES = range(96)
ALL = frozenset(RULES)
WORLDS = ("return", "novel", "third", "shuffle")
CHALLENGE = ("uniform", "challenge", "split", "late")
TIMING = ("uniform", "challenge", "split", "switch", "fallback", "wait", "coin", "fitted")
UNIT = 65536
T = 16 * 10**9
DEN = T * UNIT
SCALE = DEN**2


def line(row):
    return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def rules(public):
    """Apply every signed translation to the three faces, in hypothesis order."""
    if type(public) is not int or not 0 <= public < 2**48:
        raise ValueError("Invalid public panel")
    words = []
    for face in range(3):
        ones = [j for j in SITES if public >> (16 * face + j) & 1]
        for shift in SITES:
            image = sum(1 << (j ^ shift) for j in ones)
            words.extend((image, image ^ 65535))
    return words


def schedule(s):
    rng = np.random.default_rng(810_000_000 + s)
    a = int(rng.integers(96))
    b = int(rng.choice([h for h in RULES if h // 32 != a // 32]))
    third, = {0, 1, 2} - {a // 32, b // 32}
    x, y = np.random.default_rng(2_900_000_000 + s).integers(22, 29, 2).tolist()
    return dict(s=s, a=a, b=b, third=32 * third + b % 32, gap=16 + x, fork=16 + x + y)


def check_panel(spec, i, row, public, q, words):
    """Independently reproduce the three balanced faces, pairing and hidden worlds."""
    key = spec["s"] * 1000 + i
    rng = np.random.default_rng(820_000_000 + key)
    rng.integers(16)  # Reserved historical site draw.
    while True:
        groups = [rng.choice(16, 8, replace=False).tolist() for _ in range(3)]
        if len({0, *(reduce(xor, g) for g in groups)}) != 4:
            continue
        value = sum(1 << (16 * f + j) for f, group in enumerate(groups) for j in group)
        if len(set(rules(value))) == 96:
            break
    base = words[spec["a"]]
    target = base if i < 16 else words[spec["b"]]
    inverse = list(SITES)
    if i >= 16:
        rng = np.random.default_rng(2_200_000_000 + key)
        for bit in (0, 1):
            group = [j for j in SITES if base >> j & 1 == bit]
            for dst, src in zip(rng.permutation(group), group, strict=True):
                inverse[dst] = src
    twin = sum(((target >> src) & 1) << dst for dst, src in enumerate(inverse))
    site = int(np.random.default_rng(2_300_000_000 + key).integers(16))
    counts = row["zero"]
    if (len(counts) != 64 or any(type(n) is not int or not 0 <= n <= 112 for n in counts)
            or (public, q) != (value, site)
            or row != dict(s=spec["s"], i=i, public=value, zero=counts, truth=[target, twin],
                           q=site, mapped=inverse.index(site))):
        raise ValueError(f"Panel mismatch at {(spec['s'], i)}")
    if i < spec["fork"]:
        return [target if i < spec["gap"] else twin] * 4
    return [target, words[spec["b"] ^ 2], words[spec["third"]], twin]


def proposals(columns, evidence, saved, q):
    """Rank sites using the last five standby answers. Break ties cyclically."""
    left = ALL.intersection(*evidence[-5:])
    sizes = [len(col & left) for col in columns]
    agree = [n if saved in col else len(left) - n for col, n in zip(columns, sizes, strict=True)]
    challenge = min(SITES, key=lambda j: (agree[j], (j - q) % 16))
    split = min(SITES, key=lambda j: (abs(2 * sizes[j] - len(left)), (j - q) % 16))
    return len(left), challenge, split


def objective(policy, hits, coin, fitted):
    if hits < 0 or policy == "uniform":
        return "uniform"
    if policy == "coin":
        return "challenge" if coin else "split"
    if policy in ("late", "fallback"):
        return "challenge" if hits >= (5 if policy == "late" else 4) else "uniform"
    threshold = {"challenge": 0, "split": 6, "switch": 4, "wait": 5, "fitted": fitted}[policy]
    return "challenge" if min(hits, 5) >= threshold else "split"


def weight(gain, variance, denominator):
    ridge = variance + denominator * T**2
    rounded = ((ridge + gain) * UNIT + ridge) // (2 * ridge)
    return max(0, min(UNIT, rounded))


@dataclass(frozen=True, slots=True, eq=False)
class State:
    """Use identity keys to share only states with the same purchase history."""

    post: tuple
    ref: int
    history: tuple = (0, 0, 1)
    saved: int = -1
    recent: tuple = ()
    hits: int = -1
    swapped: int = -1
    evidence: tuple = ()

    def advance(self, prior, mean, delta, spread, col, y):
        """Update only after every observer has issued its two forecasts."""
        support = col if y else ALL - col
        hit = self.ref in support
        signed = tuple(prior[h] * (127 if h in support else 1) for h in RULES)
        grid = tuple(v * (64 + (8 * k - 60) * (1 if hit else -1))
                     for k, v in enumerate(prior[96:]))
        post = signed + grid
        sample = -16 * delta * (2 * (mean - T * hit) + delta)
        # Retention is 0, 3/4 or 1. Store both sums over a common denominator.
        g, v, d = self.history
        if sample < -4 * T**2:
            g, v, d = 0, 0, 1
        elif sample < 0:
            g, v, d = 3 * g, 3 * v, 4 * d
        history = (g + sample * d, v + spread * d, d)
        saved, recent = self.saved, self.recent
        hits, swapped, evidence = self.hits, self.swapped, self.evidence
        if hits >= 0:
            hits = hits + 1 if saved in support else 0
            swapped = swapped + 1 if (saved ^ 2) in support else 0
            evidence = (*evidence[-4:], support)
        elif saved < 0:
            winner = max(RULES, key=post.__getitem__)
            strong = winner != self.ref and 10 * post[winner] >= 9 * sum(post)
            recent = (*recent[-2:], winner if strong else -1)
            if recent == (winner,) * 3:
                saved, recent = winner, ()
        else:
            recent = (*recent[-2:], 5 * post[saved] <= sum(post))
            if recent == (True,) * 3 and weight(*history) <= UNIT // 2:
                hits = swapped = 0
        return State(post, self.ref, history, saved, recent, hits, swapped, evidence)

    def issue(self, columns, q):
        """Use signed probability margins, independently of the live learner."""
        z = sum(self.post)
        prior = tuple(3968 * v + (z if k < 96 else 2 * z) for k, v in enumerate(self.post))
        signed = sum(prior[:96])
        blend = sum((2 * k - 15) * v for k, v in enumerate(prior[96:]))
        denom = 16 * sum(prior)
        local = []
        for col in columns:
            margin = 16 * (2 * sum(prior[h] for h in col) - signed)
            aligned = blend + (margin if self.ref in col else -margin)
            local.append(16 * ((10**9 * (denom + aligned) + denom) // (2 * denom)))
        mean = sum(local) // 16
        delta = [p - mean for p in local]
        rate = weight(*self.history)
        live = tuple(UNIT * mean + rate * d for d in delta)
        parent = tuple(p if self.ref in c else DEN - p for p, c in zip(live, columns, strict=True))
        forecast = tuple(DEN * (self.saved in c) for c in columns) if self.hits >= 5 else parent
        top = next((h for h in RULES if 5 * self.post[h] >= 4 * z), -1)
        mass = -1 if self.saved < 0 else (2 * 10**9 * self.post[self.saved] + z) // (2 * z)
        low = self.saved >= 0 and 5 * self.post[self.saved] <= z
        choice = (-1, q, q) if self.hits < 0 else proposals(columns, self.evidence, self.saved, q)
        log = (self.ref, self.saved, self.hits, self.swapped, top, mass, int(low), rate, *choice)
        return log, forecast, parent, prior, mean, delta, sum(d*d for d in delta)


@dataclass(frozen=True, slots=True)
class Decision:
    log: tuple
    forecast: tuple
    parent: tuple
    testing: bool


def issue_batch(states, columns, q, policies, coin, fitted):
    # Histories with identical purchases can share the immutable calculation.
    drafts, batch = {}, []
    for k, state in enumerate(states):
        if state not in drafts:
            drafts[state] = state.issue(columns, q)
        log, forecast, parent = drafts[state][:3]
        mode = objective(policies[k % len(policies)], state.hits, coin, fitted)
        site = {"challenge": log[9], "split": log[10], "uniform": q}[mode]
        batch.append(Decision((*log, site), forecast, parent, mode == "challenge"))
    return batch, drafts


def advance_batch(states, drafts, columns, pairs):
    updated = {}
    result = []
    for state, (j, bit) in zip(states, pairs, strict=True):
        key = (state, j, bit)
        if key not in updated:
            prior, mean, delta, spread = drafts[state][3:]
            updated[key] = state.advance(prior, mean, delta[j], spread, columns[j], bit)
        result.append(updated[key])
    return result


def blind(paid, policies, streams, fitted=None, coin_rate=None):
    """Recalculate decisions and commitment using only the paid journal."""
    lines = paid.splitlines()
    if len(lines) != len(streams) * 96:
        raise ValueError("Wrong number of panels")
    width = len(policies) * len(WORLDS)
    commitment, actions, batches = sha256(), sha256(), []
    rows = map(json.loads, lines)
    for s in streams:
        warm = [1] * 96
        for i in range(96):
            public, q, *extra, pairs = next(rows)
            if type(q) is not int or q not in SITES or len(pairs) != width:
                raise ValueError("Invalid public site or observer count")
            coin = False
            if coin_rate is not None:
                n, d = coin_rate
                coin = int(np.random.default_rng(3_400_000_000 + 1000 * s + i).integers(d)) < n
                if len(extra) != 1 or extra[0] is not coin:
                    raise ValueError("Incorrect control coin")
            elif extra:
                raise ValueError("Unexpected control coin")
            words = rules(public)
            columns = [frozenset(h for h in RULES if words[h] >> j & 1) for j in SITES]
            if i >= 16:
                batch, drafts = issue_batch(states, columns, q, policies, coin, fitted)
                commitment.update(b"".join(line(v) for item in batch for v in (item.forecast, item.parent)))
                actions.update(line([item.log for item in batch]))
                batches.append(batch)
            for k, (j, bit) in enumerate(pairs):
                want = q if i < 16 else batch[k].log[-1]
                if type(j) is not int or j != want or type(bit) is not int or bit not in (0, 1):
                    raise ValueError(f"Invalid purchase at {(s, i, k)}")
            if i < 16:
                if any(pair != pairs[0] for pair in pairs):
                    raise ValueError("Different warmup answers")
                for h in columns[q] if pairs[0][1] else ALL - columns[q]:
                    warm[h] *= 127
                if i == 15:
                    ref = max(RULES, key=warm.__getitem__)
                    states = [State(tuple(warm) + (2 * 64**16,) * 16, ref)] * width
            else:
                states = advance_batch(states, drafts, columns, pairs)
    return batches, commitment.hexdigest(), actions.hexdigest()
