"""Compute the preregistered paired comparisons and timing checks from stream totals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B inquiry.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from statistics import median

from timing import DEN

WORLDS = ("return", "novel", "third", "shuffle")
STABLE = ("novel", "third")
GROUPS = ("gap", "early_return", *WORLDS)
SCALE = DEN**2


def pooled(rows):
    c = Counter()
    for r in rows:
        c.update(r)
    n = c["n"]
    return dict(**c, affected=sum(r["uses"] > 0 for r in rows), fraction=c["uses"]/n,
                brier=c["loss"]/(SCALE*16*n), held_brier=c["held"]/(SCALE*c["common"]),
                parent_brier=c["live"]/(SCALE*16*n))


def paired(rows, p, other, field):
    differences = [r[p][field]-r[other][field] for r in rows]
    return dict(wins=sum(x < 0 for x in differences), losses=sum(x > 0 for x in differences),
                ties=differences.count(0))


def decide(p, summary, pairs, events):
    protection, learning = {}, {}
    for world in STABLE:
        group = summary[world]
        c, a, split = (group[k] for k in (p, "challenge", "split"))
        fewer = pairs[world][p]["split"]["uses"]
        better = pairs[world][p]["challenge"]["loss"]
        protection[world] = (a["uses"] < split["uses"] and 2*c["uses"] <= a["uses"]+split["uses"]
                             and c["affected"] < split["affected"] and fewer["wins"] > fewer["losses"])
        learning[world] = (c["loss"] < a["loss"] and better["wins"] > better["losses"]
                           and c["at80"] > a["at80"]
                           and 200*(c["loss"]-split["loss"]) <= SCALE*16*c["n"])

    def within(key, value, scale):
        g = summary[key]
        return 50*(g[p][value]-g["uniform"][value]) <= scale*g[p]["n"]

    guards = (events[p]["prompt"]+3 >= events["uniform"]["prompt"]
              and within("early_return", "loss", 16*SCALE)
              and within("shuffle", "loss", 16*SCALE) and within("shuffle", "uses", 1))
    return dict(protect=protection, learn=learning, preserve=guards,
                combined=guards and all(protection.values()) and all(learning.values()))


def delays(sequence):
    observed = [t for t in sequence if t is not None]
    return dict(observed=len(observed), censored=len(sequence)-len(observed),
                median=median(observed) if observed else None)


def finish(streams, policies, fitted):
    summary, pairs, events, matched = {}, {}, {}, {}
    for key in GROUPS:
        records = [s["scores"][key] for s in streams]
        summary[key] = {p: pooled([r[p] for r in records]) for p in policies}
        pairs[key] = {p: {ref: {field: paired(records, p, ref, field)
                               for field in ("uses", "loss", "held")}
                          for ref in policies} for p in ("switch", fitted)}
    for p in policies:
        rows = [s["events"][p] for s in streams]
        events[p] = dict(prompt=sum(r["prompt"] for r in rows),
                         active_at_fork=sum(r["first"] == 0 for r in rows),
                         recall=delays([r["first"] for r in rows]),
                         first80={w: delays([r["first80"][w] for r in rows]) for w in STABLE})
    for w in WORLDS:
        c = Counter()
        for s in streams:
            c.update(s["matched"][w])
        matched[w] = c
    return dict(policies=list(policies), fitted=fitted, scale=SCALE, summary=summary, paired=pairs,
                events=events, matched=matched, streams=streams,
                criteria={name: decide(p, summary, pairs, events)
                          for name, p in (("switch", "switch"), ("fitted", fitted))})
