"""Exact follow-up over the ordinary matching population, with frozen policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
import json

from run import HERE, RESULT, digest, encode, sources
from worlds import Bench, Trial, measure, require
from observers import Table, choices, key, observe, pick
from votes import (HIGH, LOW, coverage, dimension, histogram, information, metrics,
                   symmetry_count)
from evaluate import BASELINES, credit, number
from stability import repeat
from controls import hist_text

OUTPUT = HERE / "census.json"
QUESTION = (0, 2)


def matchings(ports):
    """Yield each partial matching once, including the empty one."""
    if not ports:
        yield ()
        return
    i, *rest = ports
    yield from matchings(rest)
    for j in rest:
        if (i, j) != QUESTION:
            for tail in matchings([p for p in rest if p != j]):
                yield ((i, j),)+tail


def action(n, pairs):
    out = list(range(1, n+1))
    for i, j in pairs:
        out[i], out[j] = out[j], out[i]
    return tuple(out)


@dataclass(frozen=True)
class Arm:
    public: tuple
    hist: tuple
    df: int
    maps: int
    singles: int

    def utilities(self):
        return tuple(coverage(dict(self.hist), t) for t in (LOW, HIGH))

    def scores(self, n):
        hist = dict(self.hist)
        values = metrics(hist, self.df, n)
        values["coupling"] = F(self.maps, self.singles)
        # Common factor |G|/|H_A| and log do not affect the ordering.
        values["excess"] = information(hist)
        return values


def catalogue(n):
    anchor = action(n, [(i, i+1) for i in range(0, n, 2)])
    sizes, groups, examples = Counter(), Counter(), {}
    for pairs in matchings(list(range(n))):
        if not pairs:
            continue
        sizes[len(pairs)] += 1
        b = action(n, pairs)
        if b == anchor:
            continue
        routes = (anchor, b)
        arm = Arm(key(routes, QUESTION), tuple(sorted(histogram(routes, QUESTION).items())),
                  dimension(routes), symmetry_count(routes), symmetry_count((b,)))
        groups[arm, len(pairs)] += 1
        examples.setdefault(arm, b)
    return anchor, sizes, groups, examples


def weigh(groups, sizes):
    """Exact counts and unnormalized sampler masses per unordered pair."""
    out = defaultdict(Counter)
    for (a, k), (b, j) in combinations_with_replacement(groups, 2):
        m, n = groups[a, k], groups[b, j]
        count = m*(m-1)//2 if (a, k) == (b, j) else m*n
        if count:
            out[a, b]["uniform"] += count
            out[a, b]["sampler"] += F(count, sizes[k]*sizes[j])
    return out


def decisions(a, b, n, tables):
    scores = a.scores(n), b.scores(n)
    fixed = {name: pick(s[name] for s in scores) for name in BASELINES}
    ua, ub = a.utilities(), b.utilities()
    fixed["fixed_oracle"] = pick((sum(ua), sum(ub)))
    best = [pick(u) for u in zip(ua, ub, strict=True)]
    values = Counter()
    wins = {}
    for i, t in enumerate((LOW, HIGH)):
        u = ua[i], ub[i]
        plans = choices(tables, (a.public, b.public), t)
        plans.update(fixed, oracle=best[i])
        for name, arm in plans.items():
            values[name] += credit(u, arm)/2
        wins[t] = plans["adaptive"] == best[i]
    return set(best) == {0, 1}, all(wins.values()), values


def summary(weights, scores):
    return {kind: {k: number(F(v, mass)) for k, v in scores[kind].items()}
            for kind, mass in weights.items() if mass}


def audit_small(sizes, groups, pairs):
    """Bypass grouped weights and count each six-port comparison directly."""
    all_items = [item for item, count in groups.items() for _ in range(count)]
    count = Counter()
    weighted = Counter()
    for (a, k), (b, j) in combinations(all_items, 2):
        key_pair = frozenset((a, b))
        count[key_pair] += 1
        weighted[key_pair] += F(1, sizes[k]*sizes[j])
    got, masses = Counter(), Counter()
    for pair, w in pairs.items():
        got[frozenset(pair)] += w["uniform"]
        masses[frozenset(pair)] += w["sampler"]
    require(count == got and weighted == masses, "Incorrect census grouping")
    return sum(count.values())


def population(n, tables):
    anchor, sizes, groups, examples = catalogue(n)
    weights = weigh(groups, sizes)
    buttons = sum(groups.values())
    totals, crossed = Counter(), Counter()
    scores, hard = defaultdict(Counter), defaultdict(Counter)
    solved, types = Counter(), Counter()
    bench, witness = Bench(), None
    seen = set()
    for (a, b), weights_ab in weights.items():
        conflict, optimum, values = decisions(a, b, n, tables)
        for kind, mass in weights_ab.items():
            totals[kind] += mass
            for method, value in values.items():
                scores[kind][method] += mass*value
            if conflict:
                crossed[kind] += mass
                solved[kind] += mass*int(optimum)
                for method, value in values.items():
                    hard[kind][method] += mass*value
        if conflict:
            shape = sorted(tuple(map(str, x.utilities())) for x in (a, b))
            types[str(shape)] += weights_ab["uniform"]
            if n == 10 and frozenset((a, b)) not in seen:
                seen.add(frozenset((a, b)))
                trial = Trial((anchor, examples[a], examples[b]), QUESTION, (1,)*n,
                              tuple(range(n, 0, -1)))
                obs = measure(bench, trial, "conflict")
                observe(trial, obs)
                if witness is None:
                    witness = dict(menu=trial.routes, pair=QUESTION,
                                   hist=[hist_text(dict(x.hist)) for x in (a, b)],
                                   average={k: str(v) for k, v in values.items()})
    require(totals["uniform"] == buttons*(buttons-1)//2, "Missing menus")
    # Independently normalize the mass after excluding identical draws.
    before = sum(sizes.values())
    m = len(sizes)
    diagonal = sum(F(1, z) for z in sizes.values()) - F(1, sizes[m]**2)
    norm = ((m-F(1, sizes[m]))**2-diagonal)/2
    require(totals["sampler"] == norm and buttons == before-1, "Bad conditional weights")
    report = dict(sizes=dict(sizes), legal_alternatives=buttons, classes=len(examples),
                  menus=totals["uniform"], strict_conflicts=crossed["uniform"],
                  conflict_rate={k: number(crossed[k]/mass) for k, mass in totals.items()},
                  optimal_both={k: number(solved[k]/mass) for k, mass in crossed.items()},
                  average=summary(totals, scores), strict=summary(crossed, hard),
                  conflict_types=dict(types), example=witness)
    if n == 6:
        report["individual_comparisons"] = audit_small(sizes, groups, weights)
    else:
        report.update(physical_menus=len(seen), tape=bench.receipt())
        report["sensitivity"] = repeat(weights, tables, report["average"])
    return report


def replay_census(write=False):
    primary = json.loads(RESULT.read_bytes())
    require(primary["sha256"] == sources(), "Stale primary report")
    tables = [Table((tuple(row["key"]), F(c)) for row in cells
                    for c, w in row["counts"].items() for _ in range(w))
              for cells in primary["training"]]
    require(encode([t.export() for t in tables]) == encode(primary["training"]), "Table drift")
    data = dict(primary_sha256=digest(RESULT), code_sha256=digest(HERE/"census.py"),
                sensitivity_sha256=digest(HERE/"stability.py"),
                design_sha256=digest(HERE/"CENSUS.md"), six=population(6, tables),
                ten=population(10, tables))
    blob = encode(data)
    if write:
        OUTPUT.write_bytes(blob)
    require(blob == OUTPUT.read_bytes(), "Census differs from replay")
    print("Census", data["ten"]["menus"], "strict reversals",
          data["ten"]["strict_conflicts"], digest(OUTPUT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay_census(parser.parse_args().write)
