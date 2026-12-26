"""Regenerate decisions with signed margins, rational history and an independent quadratic check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B inspect_online.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from statistics import median

import numpy as np

from paired_views import HERE, RECORDS, TAPE, digest, encode, require, seal
from inspect_trust import START, after, before, draw, revise, schedule, start
from online import RESULT, TRACE, sources

EXTRA = HERE / "audit.json"
ARMS = ("forward", "reverse", "only_rule", "only_shuffle", "random")
WEIGHTS = dict(mean=0, quarter=16384, half=32768, three_quarters=49152, full=65536)
METHODS = [*WEIGHTS, "online", "cumulative", "variance", "rate"]
M, U = 16*10**9, 65536
AREA = 16*M*M
LOSS = AREA*U**2


def check_panel(row, s, i, a, b):
    _, x, words, _, _ = draw(s, i)
    require((row["s"], row["i"], row["public"]) == (s, i, x), "Public view")
    require(len(row["zero"]) == 64 and min(row["zero"]) >= 0 and max(row["zero"]) <= 112, "Vote")
    site = int(np.random.default_rng(2300000000+s*1000+i).integers(16))
    base = words[a]
    coherent = base if i < 16 else words[b]
    inverse = dict(enumerate(range(16)))
    if i >= 16:
        r = np.random.default_rng(2200000000+s*1000+i)
        for flag in (0, 1):
            group = [j for j in range(16) if (base >> j) % 2 == flag]
            inverse.update(zip(map(int, r.permutation(group)), group, strict=True))
    twin = sum(((coherent >> inverse[k]) & 1) << k for k in range(16))
    other = next(k for k, orig in inverse.items() if orig == site)
    require(row["truth"] == [coherent, twin] and (site, other) == (row["q"], row["mapped"]),
            "Control or query")
    require(all((base >> k & 1) == (base >> inverse[k] & 1) for k in inverse)
            and len(set(inverse.values())) == 16, "Changed reference stratum")
    require((coherent >> site & 1) == (twin >> other & 1), "Unpaired probes")
    return words, [frozenset(h for h, w in enumerate(words) if w >> j & 1) for j in range(16)]


def aligned(w, name, cols, ref):
    # Reconstruct probabilities from signed margins, without the experiment forecaster.
    refreshed, z, d = before(name, w, cols, ref)
    p = [16*((10**9*(d+(v if ref in cols[j] else -v))+d)//(2*d)) for j, v in enumerate(z)]
    return refreshed, p


def clip(value):
    scaled = min(Fraction(1), max(Fraction(0), value))*U + Fraction(1, 2)
    return scaled.numerator // scaled.denominator


def score_face(rows, truth, anchor, cut):
    out = Counter(n=1, weight=cut["online"], projected=cut["variance"])
    for m, ps in rows.items():
        correct = incorrect = abstain = error = 0
        for j, p in enumerate(ps):
            one = p if anchor >> j & 1 else U*M-p
            truth_one = truth >> j & 1
            error += (one-U*M*truth_one)**2
            hit = (one >= U*M//2) == truth_one
            sure = one <= U*M//10 or one >= 9*U*M//10
            correct += hit
            incorrect += not hit and sure
            abstain += not sure
        out[m] = error
        out[m+"_correct"], out[m+"_wrong"], out[m+"_held"] = correct, incorrect, abstain
    return out


def one_step(state, row, path, arm, shuffled, ref, cols, anchor):
    local_w, rate_w, g, v, total_g, total_v = state
    lp, local = aligned(local_w, "partial", cols, ref)
    rp, rate = aligned(rate_w, "rate", cols, ref)
    avg = sum(local)//16
    variance = sum(q*q for q in local)-16*avg*avg
    # Use rational accumulators, without any fixed-point memory state.
    def blend(gain, spread):
        return clip(Fraction(1, 2) + Fraction(gain, 2*(spread+AREA//16)))
    weights = dict(**WEIGHTS, online=blend(g, v), cumulative=blend(total_g, total_v),
                   variance=clip(Fraction(4*variance, AREA)))
    predicted = {m: [(U-w)*avg+w*x for x in local] for m, w in weights.items()}
    predicted["rate"] = [U*x for x in rate]
    # Only now consult the site and the selected answer.
    j = row["mapped"] if shuffled else row["q"]
    truth = row["truth"][int(shuffled)]
    y = truth >> j & 1
    z = row["zero"][48+j]
    n = 256-z if y else z
    equal = int((anchor >> j & 1) == y)
    # Factored difference of squares.
    gain = 16*(avg-local[j])*(avg+local[j]-2*M*equal)
    new = (after("partial", lp, cols[j], ref, y), after("rate", rp, cols[j], ref, y),
           g*Fraction(3, 4)+gain, v*Fraction(3, 4)+variance, total_g+gain, total_v+variance)
    c = score_face(predicted, truth, anchor, weights)
    actual = (c["mean"]-c["full"])//(U*U)
    c.update(paid=gain, gain=actual, variance_sum=variance)
    w = weights["online"]
    require(path["outcomes"][arm] == [j, n, w, weights["cumulative"], weights["variance"],
                                      avg, variance, gain, actual], "Journal mismatch")
    c.update(above=int(w > U//2), neutral=int(w == U//2))
    if actual:
        label = "positive" if actual > 0 else "negative"
        c[label] = 1
        c[label+"_credit"] = 1 if w == U//2 else 2*int((w > U//2) == (actual > 0))
    return new, c


def check_scores(tables, stored):
    require(tables.keys() == stored.keys(), "Missing score groups")
    for k, c in tables.items():
        n = c["n"]
        d = stored[k]
        p, q = [round(c[t+"_credit"]/(2*c[t]), 10) if c[t] else None for t in ("positive","negative")]
        expected = dict(n=n, weight=round(c["weight"]/(U*n), 10), above=c["above"],
                        neutral=c["neutral"], mean_variance_weight=round(c["projected"]/(n*U), 10),
                        paid_gain=round(c["paid"]/(AREA*n), 10), actual_gain=round(c["gain"]/(AREA*n), 10),
                        positive=c["positive"], negative=c["negative"], zero=n-c["positive"]-c["negative"],
                        positive_recall=p, negative_recall=q,
                        balanced=round((p+q)/2, 10) if None not in (p, q) else None)
        require({f: v for f, v in d.items() if f != "methods"} == expected, f"Sign score {k}")
        for m in METHODS:
            correct, held = c[m+"_correct"], c[m+"_held"]
            require(d["methods"][m] == dict(brier=round(c[m]/(LOSS*n), 10), correct=correct,
                    held=held, wrong=c[m+"_wrong"], coverage=round(1-held/(16*n), 10),
                    accuracy=round(correct/(16*n), 10)), f"Probability score {k}/{m}")


def check_stream(s, rows, journal, tables, counts):
    a, b, _, _ = schedule(s)
    r = np.random.default_rng(2400000000+s)
    t1, t2 = int(r.integers(39, 46)), int(r.integers(65, 72))
    random_bits = r.integers(2, size=80)
    warm = START
    primary, late, lag = Counter(), Counter(), defaultdict(list)
    for i in range(96):
        row = next(rows)
        rules, cols = check_panel(row, s, i, a, b)
        if i < 16:
            j = row["q"]
            warm = revise(warm, cols[j], (rules[a] >> j) % 2)
            counts["warmup"] += 1
            if i == 15:
                ref = warm.index(max(warm[:96]))
                counts["learned_A"] += ref == a
                states = dict.fromkeys(ARMS, (start(warm, "partial"), start(warm, "rate"), 0, 0, 0, 0))
            continue
        path = next(journal)
        require([s, i, ref] == [path["s"], path["i"], path["ref"]], "Trace indices")
        counts["sensors"] += 1
        counts["different_sites"] += row["q"] != row["mapped"]
        segment = 0 if i < t1 else 1 if i < t2 else 2
        age = i - [16, t1, t2][segment]
        roles = [segment == 1, segment != 1, False, True, random_bits[i-16] == 0]
        for arm, shuffled in zip(ARMS, roles, strict=True):
            states[arm], c = one_step(states[arm], row, path, arm, bool(shuffled), ref, cols, rules[ref])
            counts["purchases"] += 1
            label = "shuffled" if shuffled else "coherent"
            if arm in ("forward", "reverse"):
                primary.update(c)
                tables["primary"].update(c)
                tables[label].update(c)
                if age >= 12:
                    late[label] += c["weight"]
                    tables["late_"+label].update(c)
                if segment:
                    lag[label, segment].append(c["weight"])
                    if age < 4:
                        tables["first4_"+label].update(c)
                    if age < 12:
                        tables["early_"+label].update(c)
                    tables[("middle_" if segment == 1 else "returning_")+label].update(c)
            else:
                tables[arm].update(c)
                if arm == "random":
                    tables["random_"+label].update(c)
        if a == ref:
            require(len({x[1] for x in states.values()}) == 1, "Rate state mismatch")
    delays = {}
    for label in ["coherent", "shuffled"]:
        values = []
        for step in [1, 2]:
            evidence = [x > 32768 if label == "coherent" else x < 32768 for x in lag[label, step]]
            values.append(next((t for t in range(3, len(evidence)+1) if all(evidence[t-3:t])), None))
        delays[label] = values
    return dict(s=s, ref=ref, switches=[t1, t2], gap=late["coherent"]-late["shuffled"],
                late_n=80-3*12, delays=delays, **primary)


def quadratic(c):
    # Fit the loss polynomial independently from the three benchmark losses.
    curvature = 2*(c["mean"]+c["full"]-2*c["half"])
    slope = c["full"]-c["mean"]-curvature
    return c["mean"], slope, curvature


def check_decision(data, streams, tables):
    p = tables["primary"]
    base, slope, curvature = quadratic(p)
    require(curvature == U*U*p["variance_sum"] and curvature > 0, "Invalid curvature")
    optimum = min(Fraction(1), max(Fraction(0), Fraction(-slope, 2*curvature)))
    best_loss = base+optimum*slope+optimum**2*curvature
    require(data["hindsight"] == dict(weight=round(float(optimum), 10),
            brier=round(float(best_loss/(LOSS*p["n"])), 10)), "Best constant")
    def delta(row, method):
        if method == "hindsight":
            b, m, a = quadratic(row)
            return row["online"] - (b+m*optimum+a*optimum**2)
        return row["online"]-row[method]
    for method in (*METHODS, "hindsight"):
        if method != "online":
            vals = [delta(r, method) for r in streams]
            require(data["paired"][method] == dict(wins=sum(x < 0 for x in vals),
                losses=sum(x > 0 for x in vals), ties=vals.count(0),
                brier_delta=round(float(sum(vals)/(LOSS*p["n"])), 10)), "Paired stream wins")
    for label in ("coherent", "shuffled"):
        times = [x for r in streams for x in r["delays"][label] if x is not None]
        require(data["delays"][label] == dict(events=len(times), censored=64-len(times),
                median=median(times) if times else None), "Switch delay")
    diff = Fraction(sum(r["gap"] for r in streams), 32*44*U)
    pos = sum(r["gap"] > 0 for r in streams)
    bal = (Fraction(p["positive_credit"], p["positive"]) + Fraction(p["negative_credit"], p["negative"]))/4
    tracking = pos >= 24 and diff*5 >= 1 and bal*20 > 11
    improvement = all(p["online"] < p[k] and sum(r["online"] < r[k] for r in streams) >= 24
                      for k in ("full", "half", "mean"))
    require([data[k] for k in ("late_difference", "positive_streams", "tracking_pass", "forecast_pass")] ==
            [round(float(diff), 10), pos, tracking, improvement], "Registration decision")
    return tracking, improvement


def audit(write=False):
    data = json.loads(RESULT.read_bytes())
    tape = json.loads(TAPE.read_bytes())
    require(data["sources"] == sources() and digest(TRACE) == data["trace"] and
            digest(RECORDS) == tape["records"], "Changed inputs")
    rows = iter(map(json.loads, RECORDS.read_bytes().splitlines()))
    log = iter(map(json.loads, TRACE.read_bytes().splitlines()))
    tables, counts = defaultdict(Counter), Counter()
    streams = [check_stream(s, rows, log, tables, counts) for s in range(800, 832)]
    require(next(rows, None) is None and next(log, None) is None, "Unexpected records")
    require(data["counts"] == dict(counts) and data["streams"] == streams and
            data["totals"] == tables, "Stream totals")
    check_scores(tables, data["summary"])
    tracking, improvement = check_decision(data, streams, tables)
    result = dict(tracking=tracking, improvement=improvement, score_rows=len(tables)*len(METHODS),
                  forecasts=counts["purchases"]*len(METHODS), raw=digest(RESULT),
                  checker=digest(HERE / "inspect_online.py"),
                  margins=digest(HERE.parent / "partial_trust/inspect_trust.py"),
                  draws=digest(HERE.parent / "prior_revision/crosscheck.py"))
    seal(EXTRA, encode(result), write)
    print("Independent replay", result["score_rows"], "score rows and", result["forecasts"],
          "forecasts", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
