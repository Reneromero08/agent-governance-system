"""Compute exact paired loss totals and the three registered decision criteria.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from statistics import mean

from questions import DEN, POLICIES

WORLDS = ("return", "novel", "third", "shuffle")
NEGATIVE = WORLDS[1:]
SCALE = DEN**2


def score(choices, word, q):
    common = set(range(16)) - {c.site for c in choices}
    for c in choices:
        error = [(p-DEN*(word >> j & 1))**2 for j, p in enumerate(c.forecast)]
        parent = sum((p-DEN*(word >> j & 1))**2 for j, p in enumerate(c.parent))
        yield Counter(n=1, uses=int(c.state[2] >= 5), changed=int(c.site != q),
                      loss=sum(error), parent=parent, common=len(common),
                      held=sum(error[j] for j in common))


def summarize(rows):
    t = Counter()
    for row in rows:
        t.update(row)
    return dict(n=t["n"], uses=t["uses"], affected=sum(r["uses"] > 0 for r in rows),
                fraction=t["uses"]/t["n"], changed=t["changed"], common_sites=t["common"],
                brier=t["loss"]/(SCALE*16*t["n"]), parent=t["parent"]/(SCALE*16*t["n"]),
                held=t["held"]/(SCALE*t["common"]))


def paired(rows, key):
    diffs = [r["challenge"][key]-r["uniform"][key] for r in rows]
    return dict(fewer=sum(d < 0 for d in diffs), equal=diffs.count(0), more=sum(d > 0 for d in diffs))


def finish(streams):
    groups = {}
    for group in streams[0]["scores"]:
        rows = [s["scores"][group] for s in streams]
        groups[group] = {p: summarize([r[p] for r in rows]) for p in POLICIES}
        groups[group]["paired"] = {k: paired(rows, k) for k in ("uses", "loss", "held")}
    returns = {}
    for p in POLICIES:
        events = [s["returns"][p] for s in streams]
        delay = [r["first"] for r in events if r["first"] is not None]
        returns[p] = dict(prompt=sum(r["prompt"] for r in events), strict=sum(r["strict"] for r in events),
                          carried=dict(Counter(str(r["carried"]) for r in events)),
                          delay=dict(Counter(str(r["first"]) for r in events)),
                          mean_delay=mean(delay) if delay else None, ever=len(delay))
    strict = [s["separation"] for s in streams if s["separation"] is not None]
    opportunities = dict(eligible=len(strict), **{k: sum(v[k] for v in strict)
                                                for k in ("possible", "uniform", "challenge")})
    matched = {}
    for name in NEGATIVE:
        matched[name] = {}
        for window in ("standby", "risk"):
            total = Counter()
            for s in streams:
                total.update(s["matched"][name][window])
            matched[name][window] = dict(total)

    def improved(g):
        u, c = g["uniform"], g["challenge"]
        pair = g["paired"]["uses"]
        return (2*c["uses"] <= u["uses"] and c["uses"] < u["uses"] and
                c["affected"] < u["affected"] and pair["fewer"] > pair["more"])

    def within(g, metric):
        return g["challenge"][metric]-g["uniform"][metric] <= .020

    tests = dict(prevent=all(improved(groups[k]) for k in ("novel", "third")),
                 preserve=(returns["uniform"]["prompt"]-returns["challenge"]["prompt"] <= 3
                           and within(groups["early_return"], "brier")),
                 costs=(all(within(groups[k], "brier") for k in NEGATIVE)
                        and within(groups["shuffle"], "fraction")))
    return dict(summary=groups, returns=returns, matched=matched, separation=opportunities,
                criteria=tests, combined=all(tests.values()), streams=streams)
