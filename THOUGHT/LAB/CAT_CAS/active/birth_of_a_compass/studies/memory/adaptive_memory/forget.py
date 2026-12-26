"""Score the frozen training policy, constant competitors and hidden continuations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forget.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
import json

from public_run import predict, RECEIPT
from panels import ARMS, HERE, IDS, POLICY, digest, encode, load, paths, require, schedule, seal, worlds
from scorecard import delay, finish, score

RESULT = HERE / "results.json"


def stream(s, rows, predictions, totals, lags, competitors):
    plan = schedule(s)
    cuts, _ = plan
    first, second = cuts
    data = dict(s=s, switches=cuts, primary=Counter(), first4=Counter())
    weights, last = defaultdict(list), {}
    for i in range(96):
        row = next(rows)
        require((row["s"], row["i"]) == (s, i), "Disordered panel")
        if i < 16:
            continue
        age = i-(second if i >= second else first)
        stage = 2 if i >= second else 1
        issued = [next(predictions) for _ in ARMS]
        if i <= first:
            for a in (0, 1):
                require(issued[a][:2] == issued[a+2][:2], "Different forecasts before feedback")
        for idx, (arm, coherent) in enumerate(zip(ARMS, worlds("test", i, plan), strict=True)):
            face, w, evidence, k = issued[idx]
            truth = row["truth"][int(not coherent)]
            j = row["q"] if coherent else row["mapped"]
            require(evidence == face.evidence(j, truth >> j & 1), "Different paid observation")
            values = score(face, w, truth, k)
            if idx < 2:
                direction = "to_rule" if coherent else "to_shuffle"
                data["primary"].update(values)
                totals["primary"].update(values)
                if age >= 0:
                    for name, pos in competitors.items():
                        weights[direction, stage, name].append(w[pos])
                if 0 <= age < 4:
                    data["first4"].update(values)
                    for group in ("first4", direction, "step"+str(age+1), direction+"_"+str(age+1)):
                        totals[group].update(values)
                    if age > 0:
                        totals["two_four"].update(values)
                        totals[direction+"_two_four"].update(values)
                    if stage == 1:
                        totals["changed_"+direction].update(values)
                        if not age:
                            totals["instant_"+direction].update(values)
            else:
                totals[arm].update(values)
                if arm != "coin":
                    if i >= 28:
                        totals["mature_"+arm].update(values)
                        if last[arm] == 0 and i > 28:
                            totals["after_reset_"+arm].update(values)
                    if first <= i < first+4:
                        direction = "to_shuffle" if arm == "rule" else "to_rule"
                        totals["continued_"+direction].update(values)
                        if i == first:
                            totals["unchanged_"+direction].update(values)
                    last[arm] = k
    data["lag"] = {}
    for (direction, stage, name), series in sorted(weights.items()):
        key = direction+"_"+name
        t = delay(series, direction == "to_rule")
        lags[key].append(t)
        data["lag"].setdefault(key, []).append(t)
    return data


def replay(write=False):
    # Freeze every forecast from the redacted observations before opening the raw journal.
    forecasts = iter(predict(write))
    model = json.loads(POLICY.read_bytes())
    rows = iter(load("test"))
    totals, lags = defaultdict(Counter), defaultdict(list)
    competitors = dict(learned=0, delayed=1, parent=14, fixed=2+model["constant"])
    streams = [stream(s, rows, forecasts, totals, lags, competitors) for s in IDS["test"]]
    require(next(rows, None) is None and next(forecasts, None) is None, "Extra forecasts")
    data = finish(totals, streams, lags, model)
    data.update(tape=digest(paths("test")[2]), public=digest(RECEIPT),
                code=digest(HERE / "forget.py"), scoring=digest(HERE / "scorecard.py"))
    seal(RESULT, encode(data), write)
    print("Gates", data["gates"], "overall", data["passed"], flush=True)
    for group in ("primary", "first4"):
        print(group, {k: data["paired"][group][k] for k in ("r12", data["trained_fixed"], "delayed")})
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
