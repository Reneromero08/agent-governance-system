"""Compute exact pre-purchase losses and the registered stream and specificity criteria.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B recall.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from math import lcm
from statistics import median

from slot import DEN, LIMITS, METHODS

# A common denominator represents both the Foreground and every uniform
# distribution over a nonempty subset of the 96 signed hypotheses.
SCALE = lcm(DEN, *range(1, 97))
AREA = SCALE*SCALE


def score(choice, truth, j, words=None, candidates=None):
    out = Counter(n=1)
    def add(key, probs, den):
        scale = (SCALE//den)**2
        errors = [(value-den*((truth >> k) & 1))**2 for k, value in enumerate(probs)]
        out[key] = scale*sum(errors)
        out["unpaid_"+key] = out[key]-scale*errors[j]
    for name in METHODS:
        add(name, choice.forecast(name), DEN)
    for name in LIMITS:
        out["uses_"+name] = int(choice.active(name))
    if candidates is not None:
        if candidates:
            add("fresh", (sum(words[h] >> k & 1 for h in candidates) for k in range(16)),
                len(candidates))
        else:
            add("fresh", [1]*16, 2)
    return out


def report(c):
    n = c["n"]
    keys = (*METHODS, "fresh") if "fresh" in c else METHODS
    return dict(n=n, uses={k: c["uses_"+k] for k in LIMITS},
                brier={k: round(c[k]/(16*n*AREA), 10) for k in keys},
                unpaid={k: round(c["unpaid_"+k]/(15*n*AREA), 10) for k in keys})


def compare(streams, group, key):
    rows = [s["scores"][group] for s in streams]
    deltas = [v["recall"]-v[key] for v in rows]
    return dict(wins=sum(v < 0 for v in deltas), ties=deltas.count(0),
                losses=sum(v > 0 for v in deltas),
                difference=round(sum(deltas)/(16*AREA*sum(v["n"] for v in rows)), 10))


def timing(values):
    chosen = [v for v in values if v is not None]
    return dict(count=len(chosen), censored=len(values)-len(chosen),
                median=median(chosen) if chosen else None)


def finish(streams, totals):
    flags = ("reference", "encoded", "asleep", "inactive", "used_early", "ambiguous",
             "below80", "exact", "new_view", "strict", "no_carry", "low_at_fork", "strict_low")
    counts = {key: sum(s[key] for s in streams) for key in flags}
    counts["paired"] = len(streams)
    arms = ("return", "novel", "shuffle", "alias")
    paired = {k: {method: compare(streams, k, method)
                  for method in ("parent", "map", "swapped", "always", "three", "seven", "fresh")}
              for k in (*arms, "early_return", "late_return")}
    ever = {k: {method: sum(s["scores"][k]["uses_"+method] > 0 for s in streams)
                for method in LIMITS} for k in (*arms, "gap")}
    delays = {key: timing([s[key] for s in streams]) for key in ("first", "unique", "posterior")}
    early = totals["early_return"]
    benefit = all(early["recall"] < early[k] and paired["early_return"][k]["wins"] >= 44
                  for k in ("parent", "swapped"))
    specificity = all(40*c["uses_recall"] <= 3*c["n"]
                      and 50*(c["recall"]-c["parent"]) <= 16*c["n"]*AREA
                      for c in (totals["novel"], totals["shuffle"]))
    gates = dict(early_recall=counts["strict"] >= 40, benefit=benefit, specificity=specificity)
    return dict(counts=counts, gates=gates, passed=all(gates.values()), ever=ever, paired=paired,
                delays=delays, scale=SCALE, summary={k: report(c) for k, c in totals.items()},
                totals=totals, streams=streams)
