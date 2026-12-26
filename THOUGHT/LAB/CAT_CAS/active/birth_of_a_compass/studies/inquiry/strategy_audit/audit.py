"""Audit the test histories without using the original policy, score or update routines.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from functools import cache
import json
from statistics import median

from arena import HERE, digest, encode, require, seal
from review import (START, evidence, margins, refit, refreshed, revise, rng, schedule, verify_world)
from crosscheck import measure
from strategy import RECORDS, RESULT, sources

EXTRA = HERE / "audit.json"
FIX = dict(target=0, p06=4096, p12=8192, p25=16384, p50=32768, p75=49152, uniform=65536)
METHODS = [*FIX, "learned", "reverse", "constant", "rate"]
WORLDS = ["stationary", "switch", "independent", "matched", "weak"]


def collect(pred, post, truth, j):
    c = {}
    for prefix, point, ignored in [("", pred, ()), ("post_", post, (j,))]:
        scores = measure(point, truth, 0, ignored)
        for field in ("loss_scaled", "correct", "abstain", "confident_wrong", "confident_correct"):
            c[prefix+field] = scores[field]
    return c


def panel(row, spec, model, w, cols, history, scores, loss):
    a, b, start, back = spec
    i = row["i"]
    u, q = rng(row["s"], i)
    split = model["chosen"]

    @cache
    def before(weights):
        top = refreshed(weights)
        z, d = pred = margins(top, cols)
        target = min(range(16), key=lambda j: abs(z[j]))
        pct = max(top[:96])*100//d
        choose = split["high"] if 100*max(top[:96]) >= split["cut"]*d else split["low"]
        limits = dict(**FIX, rate=model["rate"], learned=65536*choose, reverse=65536*(1-choose),
                      constant=65536*model["constant"])
        return top, pred, pct, target, limits

    @cache
    def posterior(weights, j, y):
        after = revise(weights, cols[j], y)
        denom = sum(after)
        flags = [after[k]*5 <= denom for k in [a, b]] + [
            after[k]*5 >= 4*denom for k in [a, b, 96]]
        return after, margins(after, cols, y), flags

    @cache
    def metric(weights, truth, j):
        top, pred, _, _, _ = before(weights)
        after, final, flags = posterior(top, j, truth >> j & 1)
        return after, flags, collect(pred, final, truth, j)

    for h, arm in enumerate(WORLDS):
        truth = row["truth"][h]
        groups = ["primary"] if h != 4 else []
        if h == 0:
            groups.append(arm)
        elif i >= start:
            groups.append(("return" if i >= back else "B") if h == 1 else arm)
        for k, m in enumerate(METHODS):
            key = arm, m
            prev = w[key]
            _, _, pct, target, limits = before(prev)
            audit = int(u < limits[m])
            j = q if audit else target
            n = evidence(row, j, truth)
            require(row["calls"][h][k] == [j, n, audit, pct, target], "Test purchase mismatch")
            w[key], flags, measured = metric(prev, truth, j)
            hit = int((truth >> j & 1) != (row["truth"][0] >> j & 1))
            history[key].append([*flags, hit, audit])
            for group in groups:
                scores[group][m].update(dict(measured, devices=1, audits=audit, hits=hit,
                    audit_hits=hit*audit, targeted_hits=hit*(1-audit), distinct=int(j != target),
                    different_target=int(target != row["ref"])))
            if h < 4:
                loss[m] += measured["loss_scaled"]
        if h >= 3:
            require(w[arm, "target"] == w["stationary", "target"], "Reference outcome differs")


def check_times(first, back, history, stream):
    for method in METHODS:
        def when(world, k, start, end=96, length=3):
            trace = history[world, method][start-16:end-16]
            for i in range(length, len(trace)+1):
                if all(row[k] for row in trace[i-length:i]):
                    return i
            return None
        expected = dict(false_drop=when("stationary", 0, 16), acquire_B=when("switch", 3, first, back),
                        recover_A=when("switch", 2, back))
        for arm in WORLDS[1:]:
            end = back if arm == "switch" else 96
            first_hit = when(arm, 5, first, end, 1)
            expected[arm+"_first"] = first_hit
            expected[arm+"_by_audit"] = (history[arm, method][first-17+first_hit][6] if first_hit else None)
            expected[arm+"_drop"] = when(arm, 0, first, end)
            if arm != "switch":
                expected[arm+"_fallback"] = when(arm, 4, first)
        require(stream["delays"][method] == expected, "Event timing differs")

def audit(write=False):
    data = json.loads(RESULT.read_bytes())
    require(data["sha256"] == sources() and data["journal"] == digest(RECORDS)
            and data["methods"] == METHODS, "Test data changed")
    model = refit()
    archive = iter(map(json.loads, RECORDS.read_bytes().splitlines()))
    scores = defaultdict(lambda: defaultdict(Counter))
    paired = defaultdict(list)
    for s in range(400, 424):
        spec = a, b, first, back = schedule(s)
        stream = data["streams"][s-400]
        require(stream["s"] == s and stream["plan"] == dict(a=a, b=b, start=first, back=back),
                "Schedule mismatch")
        history, loss, shadow = defaultdict(list), Counter(), START
        for i in range(96):
            row = next(archive)
            cols, shadow = verify_world(row, shadow, s, i, spec, False)
            if i < 16:
                j = row["ref"]
                require(row["warm"] == [j, evidence(row, j, row["truth"][0])], "Warmup mismatch")
                if i == 15:
                    weights = {(arm, m): shadow for arm in WORLDS for m in METHODS}
            else:
                panel(row, spec, model, weights, cols, history, scores, loss)
        require(loss == stream["primary_loss"], "Stream score")
        check_times(first, back, history, stream)
        for m in METHODS:
            paired[m].append(loss["learned"]-loss[m])
    require(next(archive, None) is None and len(data["streams"]) == 24, "Sample count")
    require(scores.keys() == data["scores"].keys(), "Group list")
    for group in scores:
        for m, c in scores[group].items():
            for p, sites in (("", 16), ("post_", 15)):
                n = sites*c["devices"]
                c[p+"brier"] = round(c[p+"loss_scaled"]/(n*10**12), 10)
                c[p+"accuracy"] = round(c[p+"correct"]/n, 8)
                c[p+"coverage"] = round(1-c[p+"abstain"]/n, 8)
            require(dict(c) == data["scores"][group][m], f"Score mismatch {group} {m}")
    for m, d in paired.items():
        require(data["paired"][m] == dict(wins=sum(v < 0 for v in d), ties=d.count(0),
                losses=sum(v > 0 for v in d), delta_scaled=sum(d)), "Paired comparison")
        for field, summary in data["timing"][m].items():
            x = [s["delays"][m][field] for s in data["streams"]]
            observed = [v for v in x if v is not None]
            if field.endswith("_by_audit"):
                require(sum(observed) == summary, "Wrong first audit count")
            else:
                require(dict(observed=len(observed), censored=x.count(None),
                             median=median(observed) if observed else None) == summary, "Censoring")
    require(data["best_fixed"] == min(FIX, key=lambda k: scores["primary"][k]["loss_scaled"]),
            "Fixed benchmark")
    passes = model["chosen"]["low"] != model["chosen"]["high"] and all(
        sum(paired[m]) < 0 and sum(d < 0 for d in paired[m]) >= 16 for m in ("constant", "rate"))
    require(passes == data["passed"], "Decision rule")
    result = dict(groups=len(scores), rows=len(scores)*len(METHODS), purchases=24*80*5*len(METHODS),
                  training=64*96, warmup=24*16, passed=passes, report=digest(RESULT),
                  verifier=digest(HERE / "audit.py"), prior=digest(HERE.parent / "prior_revision/crosscheck.py"))
    seal(EXTRA, encode(result), write)
    print("Independent check", result["rows"], "score rows and", result["purchases"], "purchases",
          flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
