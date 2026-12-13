"""Follow the registered endpoint repair and forecast the hidden weights and wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast212.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band212 import check, committed, finish, options, pins, require, routed
from choose188 import blind_map
from forecast202 import alarms
import forecast206
import four208
import predict208
import reader208
import retry210

EARLY = ("forecast212.py", "retry210.py", "reader208.py", "search.json", "eleven.json")
STAGES = ("edges", "predict", "extend", "four", "fifth")


def follow(args):
    src = pins(*EARLY, *reader208.SEARCH)
    packets = reader208.reader()
    plan = check("search.json")
    def step(_):
        return retry210.follow(packets, plan) if plan["abstentions"] else []
    trace = blind_map(step, [None], args)[0]
    remaining = [v["packet"] for v in trace if not v["accepted"]]
    print("Before", plan["abstentions"], "after", remaining)
    finish("edges.json", src, args.write, trace=trace, remaining=remaining,
           scope="Primary search includes the first second-sweep edge-only endpoint and at most eight additional fits.")


def plan():
    d, extra = check("search.json"), check("edges.json")
    ids = [i for i, logs in enumerate(d["logs"]) if logs[-1]["tested"][-1]["alarms"]]
    require(ids == d["abstentions"] == [case["packet"] for case in extra["trace"]], "Missing endpoint")
    for case in extra["trace"]:
        i = case["packet"]
        tests = d["logs"][i][-1]["tested"]
        start = next((j for j, r in enumerate(tests) if r["alarms"] == ["edge"]), None)
        require(start == case["start"] and len(case["steps"]) <= 8, "Wrong endpoint candidate")
        if start is not None:
            prev = tests[start]
            for item in case["steps"]:
                require(prev["alarms"] == ["edge"] and
                        prev["fit"]["wide"]["r"] == item["fit"]["global_r"], "Continuity")
                prev = item
            if case["accepted"]:
                require(case["steps"] and prev["alarms"] == alarms(prev) == [], "Invalid retry")
                d["logs"][i].append({"tested":[prev]})
                d["abstentions"].remove(i)
        else:
            require(not case["accepted"] and not case["steps"], "Unjustified retry")
    require(d["abstentions"] == extra["remaining"], "Missing failure")
    return d


def active():
    return [i for i, d in enumerate(check("predictions.json")["details"]) if d["estimates"] is not None]


def portion(name, ids):
    data = check(name)
    field = {"eleven.json":"packets", "predictions.json":"details",
             "extension.json":"rows", "four.json":"rows"}[name]
    data[field] = [data[field][i] for i in ids]
    return data


def readings(args):
    ids = active()
    size = len(check("eleven.json")["packets"])
    def restore(name, src, write, rows, **data):
        full = [None]*size
        for i, row in zip(ids, rows, strict=True):
            full[i] = row
        finish(name, src, write, rows=full, active=ids, **data)
    with patch.multiple(four208, check=lambda n: portion(n, ids), finish=restore):
        (four208.predict if args.stage == "four" else four208.hold)(args)


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    if args.stage == "fifth":
        committed("four")
    with routed(reader208, retry210, forecast206, predict208, four208,
                extra=EARLY if args.stage == "edges" else (*EARLY, "edges.json")):
        if args.stage == "edges":
            follow(args)
        elif args.stage == "predict":
            require(check("edges.json")["remaining"] == plan()["abstentions"], "Eligibility")
            def verified(name):
                require(name == "search.json", "Unexpected input")
                return plan()
            with patch.multiple(forecast206, reader=reader208.reader, check=verified, LINKS=reader208.LINKS):
                forecast206.predict(args)
        elif args.stage == "extend":
            predict208.run(args)
        else:
            readings(args)


if __name__ == "__main__":
    run(options(__doc__, STAGES))
