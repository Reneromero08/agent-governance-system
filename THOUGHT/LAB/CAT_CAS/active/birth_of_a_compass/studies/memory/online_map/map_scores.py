"""Evaluate prospective direction, Brier error, calibration and paired stream wins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B online.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from fractions import Fraction
from statistics import median

from shrinkage import UNIT, AREA, METHODS, T

FULL_SCALE = AREA*UNIT**2
D = T*UNIT


def evaluate(choice, anchor, word, paid):
    same = 65535 ^ (word ^ anchor)
    c = Counter(n=1, weight=choice.weights["online"], variance_sum=choice.spread,
                paid=paid, projected=choice.weights["variance"])
    for name, probs in choice.predictions.items():
        loss = right = wrong = abstain = 0
        for j, p in enumerate(probs):
            bit = same >> j & 1
            loss += (p-D*bit)**2
            call = p if anchor >> j & 1 else D-p
            hit = (call*2 >= D) == (word >> j & 1)
            sure = 10*max(call, D-call) >= 9*D
            right += hit
            wrong += sure and not hit
            abstain += not sure
        c[name] = loss
        c[name+"_correct"] = right
        c[name+"_wrong"] = wrong
        c[name+"_held"] = abstain
    diff = c["mean"]-c["full"]
    assert diff % (UNIT**2) == 0
    c["gain"] = diff//(UNIT**2)
    w = choice.weights["online"]
    c["above"] = int(2*w > UNIT)
    c["neutral"] = int(2*w == UNIT)
    direction = (2*w > UNIT)-(2*w < UNIT)
    if diff:
        side = "positive" if diff > 0 else "negative"
        c[side] = 1
        c[side+"_credit"] = 1 + direction*(1 if diff > 0 else -1)
    return c


def groups(arm, active, stage, age):
    label = "coherent" if active else "shuffled"
    if arm in ("only_rule", "only_shuffle"):
        return [arm]
    if arm == "random":
        return [arm, "random_"+label]
    keys = ["primary", label]
    if age >= 12:
        keys += ["late_"+label]
    if stage and age < 4:
        keys += ["first4_"+label]
    if stage and age < 12:
        keys += ["early_"+label]
    if stage:
        keys += ["returning_"+label] if stage == 2 else ["middle_"+label]
    return keys


def rounded(n, d):
    return round(n/d, 10) if d else None


def report(c):
    n = c["n"]
    metrics = {m: dict(brier=rounded(c[m], n*FULL_SCALE),
                       correct=c[m+"_correct"], wrong=c[m+"_wrong"], held=c[m+"_held"],
                       accuracy=rounded(c[m+"_correct"], 16*n),
                       coverage=rounded(n*16-c[m+"_held"], 16*n)) for m in METHODS}
    positive, negative = (rounded(c[k+"_credit"], 2*c[k]) for k in ("positive", "negative"))
    balanced = None if None in (positive, negative) else round((positive+negative)/2, 10)
    return dict(n=n, weight=rounded(c["weight"], n*UNIT), above=c["above"], neutral=c["neutral"],
                mean_variance_weight=rounded(c["projected"], n*UNIT),
                paid_gain=rounded(c["paid"], n*AREA), actual_gain=rounded(c["gain"], n*AREA),
                positive=c["positive"], negative=c["negative"], zero=n-c["positive"]-c["negative"],
                positive_recall=positive, negative_recall=negative, balanced=balanced, methods=metrics)


def hindsight(c):
    # A single constant fitted to all evaluation labels, never an online strategy.
    v, g = c["variance_sum"], c["gain"]
    w = min(Fraction(1), max(Fraction(0), Fraction(v+g, 2*v))) if v else Fraction(0)
    return w


def fixed_loss(c, w):
    return c["mean"] - UNIT**2*(w*c["gain"] + w*(1-w)*c["variance_sum"])


def delay(weights, active):
    side = 1 if active else -1
    run = 0
    for index, w in enumerate(weights, 1):
        run = run+1 if side*(2*w-UNIT) > 0 else 0
        if run == 3:
            return index
    return None


def finish(aggregates, streams):
    primary = aggregates["primary"]
    summary = {k: report(c) for k, c in aggregates.items()}
    optimal = hindsight(primary)
    fixed = fixed_loss(primary, optimal)
    hindsight_summary = dict(weight=round(float(optimal), 10),
                             brier=round(float(fixed/(primary["n"]*FULL_SCALE)), 10))
    paired = {}
    for key in (*METHODS, "hindsight"):
        if key == "online":
            continue
        gaps = [r["online"]-(r[key] if key != "hindsight" else fixed_loss(r, optimal)) for r in streams]
        paired[key] = dict(wins=sum(g < 0 for g in gaps), ties=gaps.count(0), losses=sum(g > 0 for g in gaps),
                           brier_delta=round(float(sum(gaps)/(primary["n"]*FULL_SCALE)), 10))
    times = {}
    for label in ("coherent", "shuffled"):
        values = [v for r in streams for v in r["delays"][label]]
        seen = [v for v in values if v is not None]
        times[label] = dict(events=len(seen), censored=values.count(None),
                            median=median(seen) if seen else None)
    c, s = aggregates["late_coherent"], aggregates["late_shuffled"]
    delta = Fraction(c["weight"], c["n"]*UNIT) - Fraction(s["weight"], s["n"]*UNIT)
    positive = sum(r["gap"] > 0 for r in streams)
    balance = sum(Fraction(primary[k+"_credit"], 4*primary[k]) for k in ("positive", "negative"))
    tracking = delta >= Fraction(1, 5) and positive >= 24 and balance > Fraction(11, 20)
    forecast = all(paired[k]["wins"] >= 24 and primary["online"] < primary[k]
                   for k in ("full", "mean", "half"))
    return dict(summary=summary, totals=aggregates, hindsight=hindsight_summary, paired=paired,
                delays=times, streams=streams, late_difference=round(float(delta), 10),
                positive_streams=positive, tracking_pass=tracking, forecast_pass=forecast)
