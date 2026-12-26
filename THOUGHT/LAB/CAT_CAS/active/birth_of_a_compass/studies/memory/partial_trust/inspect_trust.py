"""Reconstruct coupled worlds and score exact signed margins directly from the journal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B inspect_trust.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from functools import cache
import json
from statistics import median

import numpy as np

from surfaces import HERE, RECORDS, TAPE, digest, encode, require, seal
from trust import RESULT, PATHS, sources
from crosscheck import START, draw, revise, schedule

EXTRA = HERE / "audit.json"
J = range(16)
SCALE = 10**12
NAMES = ("current", "partial", "decoy", "rate", "keep", "fair")
SIZES = dict(two=2, four=4, six=6, eight=8, fourteen=14)


def check_world(row, s, i, spec):
    a, b, first, back = spec
    _, public, words, _, _ = draw(s, i)
    require((row["s"], row["i"], row["public"]) == (s, i, public), "Changed public view")
    require(len(row["zero"]) == 64 and 0 <= min(row["zero"]) <= max(row["zero"]) <= 112,
            "Vote failure")
    q = int(np.random.default_rng(1900000000+1000*s+i).integers(16))
    other = q
    base = words[a]
    actual = dict.fromkeys(["stable", *SIZES, "step", "replace", "shuffle"], base)
    if i >= first:
        rng = np.random.default_rng(2000000000+1000*s+i)
        groups = [np.flatnonzero([(base >> j) % 2 == flag for j in J]) for flag in (0, 1)]
        perm = [list(map(int, rng.permutation(g))) for g in groups]
        order = [j for pair in zip(*perm, strict=True) for j in pair]
        for arm, k in SIZES.items():
            actual[arm] ^= sum(2**j for j in order[:k])
        actual["step"] = actual["two"] if i < back else actual["eight"]
        if i < back:
            inverse = {}
            for g in groups:
                inverse.update(zip(map(int, rng.permutation(g)), map(int, g), strict=True))
            require(sorted(inverse) == list(J) and sorted(inverse.values()) == list(J), "Mapping")
            other = next(j for j in J if inverse[j] == q)
            actual["replace"] = words[b]
            actual["shuffle"] = sum((words[b] >> inverse[j] & 1) << j for j in J)
    require(actual == row["truth"] and (q, other) == (row["q"], row["mapped"]), "World changed")
    require((base >> q & 1) == (base >> other & 1) and
            (actual["replace"] >> q & 1) == (actual["shuffle"] >> other & 1),
            "Different signs under the paired experiment")
    return words, [frozenset(h for h, word in enumerate(words) if word >> j & 1) for j in J]


def start(w, name):
    if name in ("keep", "fair"):
        return ()
    if name == "rate":
        return (1,)*16
    if name == "current":
        return w
    return w[:96] + (w[-1] >> 4,)*16


def before(name, w, cols, anchor):
    # Independent signed margins. z/d equals 2*probability(one)-1.
    if name == "fair":
        return (), (0,)*16, 1
    if name == "keep":
        return (), tuple(1 if anchor in c else -1 for c in cols), 1
    base = ((8,)*16 if name == "rate" else
            (1,)*96 + ((32,) if name == "current" else (2,)*16))
    total = sum(w)
    prior = tuple((v << 12)-(v << 7)+total*f for v, f in zip(w, base, strict=True))
    require(sum(prior) == 4096*total, "Wrong mass")
    signed = 0 if name == "rate" else sum(prior[:96])
    blend = 0 if name == "current" else sum((2*i-15)*v for i, v in enumerate(prior[-16:]))
    h = (anchor+32) % 96 if name == "decoy" else anchor
    z = []
    for col in cols:
        p = 0 if not signed else sum(prior[k] for k in col)
        z.append(16*(2*p-signed) + (blend if h in col else -blend))
    return prior, tuple(z), 16*sum(prior)


def after(name, prior, col, anchor, y):
    if not prior:
        return ()
    if name == "current":
        return revise(prior, col, y)
    target = (anchor+32) % 96 if name == "decoy" else anchor
    hit = (target in col) == bool(y)
    grid = tuple(w*(64+(1 if hit else -1)*(8*i-60)) for i, w in enumerate(prior[-16:]))
    if name == "rate":
        return grid
    signed = revise(prior[:96]+(0,), col, y)
    return signed[:96]+grid


def scaled(n, d):
    q, r = divmod(n*SCALE, d)
    return q + int(2*r >= d)


def tally(z, d, truth, anchor):
    correct = wrong = abstain = mass = loss = 0
    for j, v in enumerate(z):
        side = v if truth >> j & 1 else -v
        mass += v if anchor >> j & 1 else -v
        loss += (d-side)**2
        correct += (v >= 0) == bool(truth >> j & 1)
        abstain += 5*abs(v) < 4*d
        wrong += 5*side <= -4*d
    r = 16-(truth ^ anchor).bit_count()
    est = mass+16*d
    delta = est-2*d*r
    c = dict(devices=1, correct=correct, abstain=abstain, confident_wrong=wrong,
             confident_correct=16-abstain-wrong, actual=scaled(r, 16), estimated=scaled(est, 32*d),
             mae=scaled(abs(delta), 32*d), mse=scaled(delta*delta, (32*d)**2),
             floor=scaled(r*(16-r), 256), brier=scaled(loss, 64*d*d))
    return c, mass < 8*d


def labels(arm, first, back, i):
    if arm == "stable":
        return [arm]
    if i < first:
        return []
    if arm in SIZES:
        return [arm] + ["primary"]*(SIZES[arm] <= 8) + [arm+"_last"]*(i > 79)
    if arm == "step":
        return ["step_early" if i < back else "step_late"]
    return [arm + ("_return" if i >= back else "")]


def check_panel(row, trace, spec, rules, cols, ref, states, scores, flags, paired, counts):
    a, b, first, back = spec
    i = row["i"]
    require((trace["s"], trace["i"], trace["anchor"]) == (row["s"], i, ref), "Forecast key")

    @cache
    def predict(name, w):
        return before(name, w, cols, ref)

    @cache
    def check(name, w, j, y):
        return after(name, predict(name, w)[0], cols[j], ref, y)

    @cache
    def evaluate(name, w, word):
        _, z, d = predict(name, w)
        return tally(z, d, word, rules[ref])

    for arm, word in row["truth"].items():
        j = row["mapped"] if arm == "shuffle" else row["q"]
        y = (word >> j) % 2
        n = row["zero"][48+j]
        n = 256-n if y else n
        counts["purchases"] += 1
        if i >= first and (arm in SIZES or arm == "step" or (arm == "shuffle" and i < back)):
            counts[arm+"_incidental"] += word in rules
        for name in NAMES:
            key = arm, name
            w = states[key]
            c, low = evaluate(name, w, word)
            post = states[key] = check(name, w, j, y)
            high = len(post) >= 96 and post[b]*5 >= 4*sum(post)
            if name == "partial":
                require(trace["arms"][arm] == [j, n, c["actual"], c["estimated"], c["brier"], int(high)],
                        "Score or exposure mismatch")
            for group in labels(arm, first, back, i):
                scores[group][name].update(c)
                if group in ("primary", "replace"):
                    paired[group][name].update({k: c[k] for k in ("devices", "mse", "brier")})
            if arm == "two" and i >= first:
                flags[name, "sparse_drop"].append(low)
            if arm in ("replace", "shuffle") and first <= i < back:
                flags[name, "replacement" if arm == "replace" else "scramble"].append(high)
    if first <= i < back:
        counts["paired_sensors"] += 1
        counts["distinct_sites"] += row["q"] != row["mapped"]
        if a == ref:
            require(states["replace", "rate"] == states["shuffle", "rate"], "Scalar separation")
            counts["paired_learned"] += 1


def verify_totals(data, scores):
    require(scores.keys() == data["scores"].keys(), "Groups")
    for group, methods in scores.items():
        require(methods.keys() == data["scores"][group].keys(), "Methods")
        for m, c in methods.items():
            n = c["devices"]
            totals = {k: c[k] for k in ("actual", "estimated", "brier", "floor", "mae", "mse")}
            out = {k: round(v/(SCALE*n), 10) for k, v in totals.items()}
            out.update({k: v for k, v in c.items() if k not in totals})
            out.update(totals=totals, accuracy=round(c["correct"]/(16*n), 8),
                       coverage=round(1-c["abstain"]/(16*n), 8),
                       location_gain=round((c["floor"]+c["mse"]-c["brier"])/(n*SCALE), 10))
            require(data["scores"][group][m] == out, f"Totals {group} {m}")


def in_a_row(flags):
    return next((k for k in range(3, len(flags)+1) if sum(flags[k-3:k]) == 3), None)


def audit(write=False):
    data = json.loads(RESULT.read_bytes())
    tape = json.loads(TAPE.read_bytes())
    require(data["hashes"] == sources() and data["forecasts"] == digest(PATHS)
            and tape["records"] == digest(RECORDS), "Journal drift")
    records = iter(map(json.loads, RECORDS.read_bytes().splitlines()))
    log = iter(map(json.loads, PATHS.read_bytes().splitlines()))
    scores, counts = defaultdict(lambda: defaultdict(Counter)), Counter()
    timing = defaultdict(list)
    require(len(data["streams"]) == 32, "Missing stream")
    for s, stream in enumerate(data["streams"], 600):
        spec = a, b, first, back = schedule(s)
        require(stream["s"] == s and stream["plan"] == dict(a=a, b=b, start=first, back=back), "Plan")
        flags, paired = defaultdict(list), defaultdict(lambda: defaultdict(Counter))
        warm = START
        for i in range(96):
            row = next(records)
            words, cols = check_world(row, s, i, spec)
            if i < 16:
                j = row["q"]
                warm = revise(warm, cols[j], words[a] >> j & 1)
                counts["warmup"] += 1
                if i == 15:
                    ref = warm.index(max(warm[:96]))
                    counts["reference_hits"] += ref == a
                    require(ref == stream["anchor"], "Reference selection")
                    states = {(arm, m): start(warm, m) for arm in row["truth"] for m in NAMES}
            else:
                check_panel(row, next(log), spec, words, cols, ref, states, scores, flags, paired, counts)
        require(all(paired[g] == stream[g] for g in ("primary", "replace")), "Stream totals")
        for m in ("partial", "current", "decoy", "rate"):
            timing[m].append({k: in_a_row(flags[m, k]) for k in ("sparse_drop", "replacement", "scramble")})
    require(next(records, None) is None and next(log, None) is None, "Extra measurements")
    require(counts == data["counts"], "Wrong counts")
    verify_totals(data, scores)
    for m, series in timing.items():
        require(series == data["timing"][m]["by_stream"], "Wrong crossing time")
        for key in series[0]:
            obs = [r[key] for r in series if r[key] is not None]
            require(data["timing"][m][key] == dict(events=len(obs), censored=32-len(obs),
                    median=median(obs) if obs else None), "Censoring")
    for group in ("primary", "replace"):
        for m in NAMES:
            if m == "partial":
                continue
            for k in ("brier", "mse"):
                d = [stream[group][m][k]-stream[group]["partial"][k] for stream in data["streams"]]
                require(data["paired"][group][m][k] == dict(wins=sum(x > 0 for x in d),
                    ties=d.count(0), losses=sum(x < 0 for x in d), difference=-sum(d)), "Paired wins")
    main = all(scores["primary"]["partial"][k] < scores["primary"]["current"][k]
               and data["paired"]["primary"]["current"][k]["wins"] >= 24 for k in ("brier", "mse"))
    replacement = (sum(r["replacement"] is None for r in timing["partial"]) <= 8 and
                   sum(r["scramble"] is not None for r in timing["partial"]) <= 2 and
                   data["paired"]["replace"]["rate"]["brier"]["wins"] >= 24)
    require(main == data["primary_passed"] and replacement == data["replacement_passed"], "Decision")
    out = dict(primary=main, replacement=replacement, sensors=32*96, forecasts=counts["purchases"]*6,
               score_rows=sum(map(len, scores.values())), paired=counts["paired_learned"],
               checks=digest(HERE / "inspect_trust.py"), report=digest(RESULT),
               comparison=digest(HERE.parent / "prior_revision/crosscheck.py"))
    seal(EXTRA, encode(out), write)
    print("Independent reconstruction", out["score_rows"], "score rows,", out["forecasts"],
          "face forecasts", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
