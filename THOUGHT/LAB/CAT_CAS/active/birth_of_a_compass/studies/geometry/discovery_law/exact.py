"""Exact comparisons against the finite population and the published Compass.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import factorial
from pathlib import Path
from random import Random
import json

from independent import count, group, inverse, replies, votes
from predict import forecast

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(routes, pairs, columns, ballots, tally):
    literal = count(columns, ballots, len(pairs))
    for (i, j), p in zip(pairs, literal, strict=True):
        result = forecast(routes, i, j)
        require(result.probability == p, (routes, i, j, result, p))
        tally[str(p)] += 1
    return literal


def small():
    frames = group(4)
    lookup = {m: i for i, m in enumerate(frames)}
    backs = list(map(inverse, frames))
    cols = [[lookup[z] for z in replies(a, frames, backs)] for a in frames]
    pairs = list(combinations(range(4), 2))
    ballots = list(votes(frames, (1,)*4, pairs))
    tallies, scores = {}, {}
    for k in (1, 2):
        tally = Counter()
        for ids in combinations(range(len(frames)), k):
            routes = [frames[a] for a in ids]
            direct = compare(routes, pairs, [cols[a] for a in ids], ballots, tally)
            if k == 1:
                scores[ids[0]] = direct
        tallies[f"4_ports_{k}_probes"] = dict(tally)
    return tallies, original(scores, frames, cols, pairs)


def original(scores, frames, cols, pairs):
    rows = [json.loads(s) for s in (HERE.parent / "records.jsonl").read_text().splitlines()]
    ties = 0
    regret = Fraction(0)
    learned = Fraction(0)
    best = Fraction(0)
    gaps = 0
    for row in rows:
        for q, picks in enumerate(row["learned_choices"]["1"]):
            ps = [scores[a][q] for a in row["routes"]]
            actual = sum(ps[pick] for pick in picks) / len(picks)
            learned += actual
            best += max(ps)
            if len(picks) > 1:
                ties += 1
                if actual < max(ps):
                    gaps += 1
                    regret += max(ps) - actual
    example = []
    i, j = pairs[2]
    for k in (1, 2):
        a = rows[6]["routes"][k]
        h = [m for m, reply in zip(frames, cols[a], strict=True) if reply == a]
        signed = {(tuple(sorted((abs(m[i]), abs(m[j])))), m[i]*m[j] < 0) for m in h}
        key = [1, len(h), len({u for u, _ in signed}), len(signed)]
        pred = forecast([frames[a]], i, j)
        example.append(dict(probe=k+1, route_id=a, route=frames[a], old_features=key,
                            images=pred.images, consistent=pred.consistent, rank=pred.rank,
                            probability=str(pred.probability),
                            recorded_answer=rows[6]["licensed_answers"]["1"][k][2]))
    require(len(rows) == 256 and rows[6]["index"] == 6 and (i, j) == (0, 3), "Changed fixture")
    require([x["probability"] for x in example] == ["0", "1/4"], "Wrong paired prediction")
    require(all(x["old_features"] == [1, 8, 4, 4] for x in example), "Feature mismatch")
    return dict(questions=len(rows)*len(pairs), learned_ties=ties,
                ties_below_optimum=gaps, expected_loss_on_ties=str(regret),
                learned_expected_hits=str(learned), optimal_expected_hits=str(best),
                example=example)


def more():
    rng = Random(31091)
    tallies = {}
    for n, reps in ((5, 72), (6, 12)):
        frames = group(n)
        pairs = list(combinations(range(n), 2))
        backs = list(map(inverse, frames))
        tally = Counter()
        for trial in range(reps):
            routes = rng.sample(frames, 1 + trial % 3)
            x = tuple(rng.choice((-1, 1)) for _ in range(n))
            cols = [replies(a, frames, backs) for a in routes]
            compare(routes, pairs, cols, list(votes(frames, x, pairs)), tally)
        tallies[f"{n}_ports_mixed"] = dict(tally)
    return tallies


def scaling():
    out = []
    for n in (12, 32, 64, 128, 256):
        cycle = tuple(range(2, n+1)) + (1,)
        flip = (-1,) + tuple(range(2, n+1))
        twist = (*cycle[:-1], -1)
        values = [forecast(menu, 0, 1).probability for menu in
                  ([cycle], [twist], [cycle, flip])]
        require(values == [Fraction(1, 2**(n-2)), 0, 1], (n, values))
        out.append(dict(ports=n, frames=(2**n)*factorial(n), max_seeds=n,
                        cycle=str(values[0]), twisted=str(values[1]), with_marker=str(values[2])))
    return out


def run_exact():
    tables, old = small()
    tables.update(more())
    total = sum(sum(hist.values()) for hist in tables.values())
    require(total == 444420, "Missing predictions")
    return dict(agreements=total, distributions=tables, compass=old, scaling=scaling())
