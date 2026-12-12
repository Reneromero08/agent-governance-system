"""FRAME: calibration. Reconstruct Commitment Distance choices with the shared observer.

Only training can simulate counterfactual purchases against the archived bank.
The held-out decision path takes the paid journal alone.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

from .compass_query_audit import (
    ALL, DEN, RULES, SCALE, SITES, State, advance_batch, check_panel, line, rules, schedule,
)


TRAIN = (4, 5, 6, 8)
TEST = (3, 7, 9)
BASES = ("random", "split")
NEVER = 11
BANK = range(1700, 1764)
FRESH = range(1900, 1964)
ROUTES = tuple(product(BASES, range(12)))


def rows(data, count):
    lines = data.splitlines()
    if len(lines) != count * 96:
        raise ValueError("Wrong number of distance panels")
    return map(json.loads, lines)


def validate(pairs, sites=None):
    for j, bit in pairs:
        if type(j) is not int or j not in SITES or type(bit) is not int or bit not in (0, 1):
            raise ValueError("Invalid paid site or answer")
    if sites is not None and [j for j, _ in pairs] != sites:
        raise ValueError("Different purchase sites")


def outcomes(spec, i, row, public, q, words, pairs, width):
    truth = check_panel(spec, i, row, public, q, words)
    if len(pairs) != 4 * width or any(
            y != (truth[n // width] >> j & 1) for n, (j, y) in enumerate(pairs)):
        raise ValueError(f"Paid answer mismatch at {(spec['s'], i)}")
    return truth


@dataclass(frozen=True, slots=True)
class Choice:
    live: tuple
    word: int
    action: tuple


def issue(states, routes, words, columns, q):
    """Only the prior history determines the live and stored forecasts.

    The threshold controls which forecast is scored later. In particular,
    ignore the shared observer's fixed five-match forecast here.
    """
    drafts = {state: state.issue(columns, q) for state in dict.fromkeys(states)}
    batch = []
    for state, (base, k) in zip(states, routes * 4, strict=True):
        log, _, live = drafts[state][:3]
        saved, hits = log[1:3]
        left, challenge, split = log[8:11]
        site = challenge if k != NEVER and hits >= k else (split if base == "split" else q)
        action = saved, hits, left, challenge, split, site
        batch.append(Choice(live, words[saved] if saved >= 0 else -1, action))
    return batch, drafts


def decisions(paid, streams, routes, training=None):
    """Issue the entire batch before advancing any branch with its answer."""
    observations = rows(paid, len(streams))
    raw = rows(training, len(streams)) if training is not None else None
    width = 4 * len(routes)
    for s in streams:
        warm = [1] * 96
        if raw is not None:
            spec = schedule(s)
        for i in range(96):
            public, q, *extra, pairs = next(observations)
            if type(q) is not int or q not in SITES or len(extra) != int(raw is not None):
                raise ValueError("Invalid distance panel")
            words = rules(public)
            columns = [frozenset(h for h in RULES if words[h] >> j & 1) for j in SITES]
            if i < 16:
                sites = [q] * width
            else:
                batch, drafts = issue(states, routes, words, columns, q)
                sites = [c.action[-1] for c in batch]
            probes = None
            if raw is not None:
                # Timing Inquiry paid for eight queries per world. Its first
                # query always buys the uniform site used to price training.
                validate(pairs)
                truth = outcomes(spec, i, next(raw), public, q, words, pairs, 8)
                if any(j != q for j, _ in (pairs if i < 16 else pairs[::8])):
                    raise ValueError("Missing uniform training probe")
                probes = [y for _, y in pairs[::8]]
                pairs = [(j, truth[n // len(routes)] >> j & 1) for n, j in enumerate(sites)]
            validate(pairs, sites)
            if i < 16:
                if any(pair != pairs[0] for pair in pairs):
                    raise ValueError("Divergent warmup")
                for h in columns[q] if pairs[0][1] else ALL - columns[q]:
                    warm[h] *= 127
                if i == 15:
                    states = [State(tuple(warm) + (2 * 64**16,) * 16, max(RULES, key=warm.__getitem__))] * width
            else:
                yield q, batch, probes
                states = advance_batch(states, drafts, columns, pairs)


def cutoff(pair, t):
    a, b = pair
    if pair == (0, 44):
        return NEVER
    return min(10, max(0, (a * (t - 5) + b + 2) // 4))


def select(loss, constant):
    """Enumerate all lines before tie-breaking, including never challenging."""
    choices = list(product((0,) if constant else range(-8, 9), range(41))) + [(0, 44)]
    costs = {p: sum(loss[t][cutoff(p, t)] for t in TRAIN) for p in choices}
    low = min(costs.values())
    ties = sorted(p for p in choices if costs[p] == low)
    winner = min(ties, key=lambda p: (abs(p[0]), -p[1], p[0]))
    held = sorted({tuple(cutoff(p, t) for t in TEST) for p in ties})
    return dict(cost=low, ties=ties, line=winner, train=[cutoff(winner, t) for t in TRAIN],
                test=[cutoff(winner, t) for t in TEST], tied_test=held)


def fit(records, observations):
    digest = sha256()
    costs = {t: [[0, 0] for _ in ROUTES] for t in TRAIN}
    for q, batch, probes in decisions(observations, BANK, ROUTES, records):
        for n, c in enumerate(batch):
            h, hits, *_, j = c.action
            digest.update(line((j, h, hits, c.live[q], c.word)))
            world, pos = divmod(n, len(ROUTES))
            y = probes[world]
            live = (c.live[q] - DEN * y)**2
            stored = SCALE * ((c.word >> q & 1) != y)
            for t in TRAIN:
                cell = costs[t][pos]
                cell[0] += stored if hits >= t else live
                if hits >= t:
                    cell[1] += stored
    result = dict(commitment=digest.hexdigest(), costs=costs, routes=ROUTES, scale=SCALE,
                  registration="ceeb28f8", train=TRAIN, held_out=TEST)
    for name, weight in (("plain", 0), ("weighted", 1)):
        losses = {t: [sum(a + weight * b for a, b in row[k::12]) for k in range(12)]
                  for t, row in costs.items()}
        local = {t: min(range(12), key=lambda k: (row[k], -k)) for t, row in losses.items()}
        result[name] = dict(local=local, loss=losses, constant=select(losses, True), affine=select(losses, False))
    return result


def policies(fitted):
    chosen = fitted["weighted"]
    learned = dict(zip(TEST, chosen["affine"]["test"], strict=True))
    fixed = dict(zip(TEST, chosen["constant"]["test"], strict=True))
    menu = {t: dict(learned=learned[t], constant=fixed[t], always=0, never=NEVER, before=t-1,
                    wait=t, fixed4=4, wrong_learned=learned[TEST[i-1]], wrong_before=TEST[i-1]-1)
            for i, t in enumerate(TEST)}
    # At zero both fallbacks select exactly the same query.
    routes = sorted({(base if k else "random", k) for base in BASES for row in menu.values() for k in row.values()})
    return menu, routes


def blind(paid, fitted):
    menu, routes = policies(fitted)
    forecasts, actions = sha256(), sha256()
    issued = []
    for _, batch, _ in decisions(paid, FRESH, routes):
        for c in batch:
            forecasts.update(line((c.live, c.word)))
        actions.update(line([c.action for c in batch]))
        issued.append(batch)
    receipt = dict(menu=menu, routes=routes, commitment=forecasts.hexdigest(),
                   purchases=sum(map(len, issued)), panels=len(issued))
    return issued, actions.hexdigest(), receipt
