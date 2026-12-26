"""Evaluate the frozen choice and fixed-rate alternatives on identically priced sensor streams.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B strategy.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
import json
from statistics import median

from arena import (ARMS, EVAL, HERE, WARM, buyer, digest, encode, journal, panels, plan,
                   private, require, seal, view, warm_site)
from beliefs import BASE, SITES, mix, predict, translations, update, vote
from policy import FIXED, certainty, rates
from scores import SCALE, measures, streak, tails
from train import FIT, frozen

LOCK = "ae0f3a7d495c5e567273910083f7990c64781aa49b1122438dca83840ec8d4f0"
RECORDS, RESULT = HERE / "records.jsonl", HERE / "results.json"
NAMES = (*FIXED, "learned", "reverse", "constant", "rate")


def sources():
    require(digest(FIT) == LOCK, "Use the committed training fit")
    return {name: digest(HERE / name) for name in ("fit.json", "review.py", "strategy.py")}


def tally(prior, after, truth, reference, ask):
    before = measures(prior, truth, reference, SITES)
    rest = measures(after, truth, reference, tuple(j for j in SITES if j != ask))
    keys = ("correct", "confident_correct", "confident_wrong", "abstain", "loss_scaled")
    return {**{k: before[k] for k in keys}, "devices": 1,
            **{"post_"+k: rest[k] for k in keys}}


def report(c):
    summary = dict(c)
    for prefix, sites in [("", 16), ("post_", 15)]:
        n = c["devices"]*sites
        summary[prefix+"brier"] = round(c[prefix+"loss_scaled"]/(n*SCALE), 10)
        summary[prefix+"accuracy"] = round(c[prefix+"correct"]/n, 8)
        summary[prefix+"coverage"] = round(1-c[prefix+"abstain"]/n, 8)
    return summary


def segments(arm, i, p):
    if arm == "stationary":
        return ("stationary", "primary")
    if arm == "weak":
        return ("weak",) if i >= p["start"] else ()
    if i < p["start"]:
        return ("primary",)
    name = ("B" if i < p["back"] else "return") if arm == "switch" else arm
    return "primary", name


def decisions(row, weights, model, p):
    rules = translations(view(row))
    u, q = private(row["s"], row["i"])

    # Shared computations only within this sensor. Each policy spends one
    # purchase even if another buyer happened to ask exactly the same thing.
    @cache
    def prepare(w):
        m = mix(w)
        prior = predict(m, rules)
        pct = certainty(m)
        return m, prior, pct, prior.dispute(), rates(model, pct)

    @cache
    def posterior(m, j, y):
        post = update(m, rules, j, y)
        return post, predict(post, rules, y), tails(post, p)

    @cache
    def evaluate(prior, after, word, j):
        return tally(prior, after, word, row["truth"][0], j)

    calls = []
    for a, arm in enumerate(ARMS):
        truth = row["truth"][a]
        trace = []
        for name in NAMES:
            key = arm, name
            m, prior, pct, target, thresholds = prepare(weights[key])
            audit = int(u < thresholds[name])
            j = q if audit else target
            n = buyer(row, truth)(j)
            y = vote(n)
            w, after, bands = posterior(m, j, y)
            weights[key] = w
            mismatch = int((truth ^ row["truth"][0]) >> j & 1)
            trace.append([j, n, audit, pct, target])
            result = dict(**evaluate(prior, after, truth, j), audits=audit, hits=mismatch,
                          audit_hits=audit*mismatch, targeted_hits=(1-audit)*mismatch,
                          different_target=int(target != row["ref"]), distinct=int(j != target))
            yield key, result, (*bands, mismatch, audit)
        calls.append(trace)
    row["calls"] = calls
    require(all(weights[arm, "target"] == weights["stationary", "target"]
                for arm in ("matched", "weak")), "Shadow histories separated")


def events(history, p):
    outcomes = {}
    first, back = p["start"]-WARM, p["back"]-WARM
    for name in NAMES:
        def event(arm, k, level, lo=first, hi=None):
            return streak(h[k] == level for h in history[arm, name][lo:hi])
        d = dict(false_drop=event("stationary", 0, -1, 0),
                 acquire_B=event("switch", 1, 1, first, back),
                 recover_A=event("switch", 0, 1, back))
        for arm in ARMS[1:]:
            rows = history[arm, name][first:back if arm == "switch" else None]
            at = next((i for i, obs in enumerate(rows, 1) if obs[3]), None)
            d[arm+"_first"] = at
            d[arm+"_by_audit"] = None if at is None else rows[at-1][4]
            d[arm+"_drop"] = streak(x[0] == -1 for x in rows)
            if arm != "switch":
                d[arm+"_fallback"] = streak(x[2] == 1 for x in rows)
        outcomes[name] = d
    return outcomes


def summarize(scores, streams, model):
    tables = {g: {m: report(c) for m, c in group.items()} for g, group in scores.items()}
    delays, paired = {}, {}
    for name in NAMES:
        delays[name] = {}
        for field in streams[0]["delays"][name]:
            sample = [r["delays"][name][field] for r in streams if r["delays"][name][field] is not None]
            if field.endswith("_by_audit"):
                delays[name][field] = sum(sample)
            else:
                delays[name][field] = dict(observed=len(sample), censored=len(streams)-len(sample),
                                            median=median(sample) if sample else None)
        diffs = [r["primary_loss"]["learned"]-r["primary_loss"][name] for r in streams]
        paired[name] = dict(wins=sum(d < 0 for d in diffs), ties=diffs.count(0),
                            losses=sum(d > 0 for d in diffs), delta_scaled=sum(diffs))
    best = min(FIXED, key=lambda m: tables["primary"][m]["loss_scaled"])
    passed = bool(model["chosen"]["cut"]) and all(paired[m]["wins"] >= 16 and
              paired[m]["delta_scaled"] < 0 for m in ("constant", "rate"))
    return dict(passed=passed, scores=tables, paired=paired, best_fixed=best,
                timing=delays, streams=streams)


def run(blocks, model):
    scores = defaultdict(lambda: defaultdict(Counter))
    streams = []
    for s in EVAL:
        p = plan(s)
        warm = BASE
        loss, history = Counter(), defaultdict(list)
        for row in blocks[s]:
            i = row["i"]
            if i < WARM:
                j = warm_site(s, i)
                n = buyer(row, row["truth"][0])(j)
                warm = update(warm, translations(view(row)), j, vote(n))
                row["warm"] = [j, n]
                if i == WARM-1:
                    weights = {(arm, name): warm for arm in ARMS for name in NAMES}
                continue
            for key, c, bands in decisions(row, weights, model, p):
                arm, name = key
                history[key].append(bands)
                for segment in segments(arm, i, p):
                    scores[segment][name].update(c)
                    if segment == "primary":
                        loss[name] += c["loss_scaled"]
        streams.append(dict(s=s, plan=p, primary_loss=loss, delays=events(history, p)))
        if (s+1) % 8 == 0:
            print(s+1-EVAL.start, "evaluation streams", flush=True)
    return summarize(scores, streams, model)


def replay(write=False, from_log=False):
    hashes = sources()
    model = frozen()
    if from_log:
        blocks = {s: [] for s in EVAL}
        for row in map(json.loads, RECORDS.read_bytes().splitlines()):
            blocks[row["s"]].append(row)
        receipt = json.loads(RESULT.read_bytes())["restoration"]
    else:
        blocks, receipt = panels(False)
    results = run(blocks, model)
    raw = journal(r for s in EVAL for r in blocks[s])
    data = dict(**results, methods=list(NAMES), sha256=hashes,
                journal=sha256(raw).hexdigest(), restoration=receipt)
    require(hashes == sources(), "Source drift")
    seal(RECORDS, raw, write)
    seal(RESULT, encode(data), write)
    print("Held-out Brier", {m: c["brier"] for m, c in results["scores"]["primary"].items()},
          "success", data["passed"], flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
