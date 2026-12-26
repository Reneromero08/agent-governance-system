"""Post-hoc audit of the value of location information, with no access to unbought labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnostic.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import defaultdict
from fractions import Fraction
import json

from surfaces import HERE, digest, encode, require, seal
from trust import PATHS, RESULT
from tracker import forecast, initialize, learn
from beliefs import BASE, translations, update, vote

EXTRA_GAIN = HERE / "diagnostic.json"


def observation_gain(pred, anchor, j, y):
    # Convert each probability to probability of agreeing with the reference.
    nums = [n if anchor >> k & 1 else pred.denominator-n for k, n in enumerate(pred.numerators)]
    target = int((anchor >> j & 1) == y)
    mean = Fraction(sum(nums), 16*pred.denominator)
    local = Fraction(nums[j], pred.denominator)
    return (mean-target)**2-(local-target)**2


def sheets():
    # The assumed initial state is independently checked by inspect_trust.py.
    # Only public faces and the actually purchased sites and votes are passed
    # to the diagnostic. The evaluator handles warmup and time windows below.
    from surfaces import RECORDS, view, buyer
    records = iter(map(json.loads, RECORDS.read_bytes().splitlines()))
    forecasts = iter(map(json.loads, PATHS.read_bytes().splitlines()))
    for s in range(600, 632):
        warm = BASE
        rows = []
        for i in range(96):
            row = next(records)
            rules = translations(view(row))
            if i < 16:
                j = row["q"]
                warm = update(warm, rules, j, vote(buyer(row, row["truth"]["stable"])(j)))
                continue
            trace = next(forecasts)
            require(trace["s"] == s and trace["i"] == i, "Time mismatch")
            rows.append((rules, {k: (v[0], vote(v[1])) for k, v in trace["arms"].items()}))
        yield s, warm, rows


def diagnose(write=False):
    report = json.loads(RESULT.read_bytes())
    require(report["forecasts"] == digest(PATHS), "Forecast mismatch")
    pooled = defaultdict(list)
    for s, warm, rows in sheets():
        ref = warm.index(max(warm[:96]))
        states = {k: initialize("partial", warm) for k in rows[0][1]}
        history = defaultdict(list)
        for library, sales in rows:
            for k, (j, y) in sales.items():
                pred = forecast("partial", states[k], library, ref)
                g = observation_gain(pred.prediction, library[ref], j, y)
                history[k].append(round(10**12*g))
                states[k] = learn("partial", pred, library, ref, j, y)
        # Use evaluator times solely to group already recorded rewards.
        p = report["streams"][s-600]["plan"]
        first, end = p["start"]-16, p["back"]-16
        for k in ("replace", "shuffle"):
            pooled[k].append(history[k][first:end])
        pooled["primary"].append([v for k in ("two", "four", "six", "eight") for v in history[k][first:]])
    summary = {}
    for k, windows in pooled.items():
        all_values = [x for w in windows for x in w]
        full = report["scores"][k]["partial"]
        require(len(all_values) == full["devices"], "Window mismatch")
        summary[k] = dict(sensors=len(all_values), positive_streams=sum(sum(w) > 0 for w in windows),
                          sampled=round(sum(all_values)/(10**12*len(all_values)), 10),
                          complete=full["location_gain"])
    result = dict(post_hoc=True, values=summary, report=digest(RESULT), code=digest(HERE / "diagnostic.py"))
    seal(EXTRA_GAIN, encode(result), write)
    print("Paid-site diagnostic", summary, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    diagnose(parser.parse_args().write)
