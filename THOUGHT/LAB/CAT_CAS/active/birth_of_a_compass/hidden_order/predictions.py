"""Commit both-half decisions and lag transfers from the anonymous sufficient counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from order_source import (HOME, CHARTS, SETTINGS, TASKS, SIZES, check, digest, journal,
                          read, rows, seal, source_hashes)
from anonymous_fit import components, fit, from_three, from_two, scores

PIN = "65b232b867c0c017792125b00b439da05d098780adc45d88bd71ae6386a1163e"


def analyze(payload, task):
    if task == 4:
        return scores(payload["raw"], payload["n"])
    return scores(payload["raw"], payload["n"], payload["sums"][task], payload["cross"][task])


def run(write=False):
    check(digest("panels.json") == PIN, "Calibration lock")
    deps = read("panels.json")["hashes"]
    check(source_hashes(HOME, deps) == deps, "Changed inputs")
    panels = iter(rows("moments.jsonl"))
    raw = bytearray()
    for setting in range(len(SETTINGS)):
        for chart in range(CHARTS):
            both = [next(panels), next(panels)]
            for half, panel in enumerate(both, 1):
                check((setting, chart, half) == (panel["setting"], panel["chart"], panel["half"])
                      and tuple(x["n"] for x in panel["levels"]) == SIZES, "Panel index")
            for j, size in enumerate(SIZES):
                fitted = {}
                for k, name in enumerate(TASKS):
                    item = fit(*(analyze(p["levels"][j], k) for p in both))
                    paths = components(item["edges"])
                    item["components"] = None if paths is None else sorted(map(len, paths))
                    fitted[name] = item
                clock = from_three(fitted["three"]["edges"])
                family = from_two(fitted["two"]["edges"])
                raw.extend(journal(dict(setting=setting, chart=chart, size=size, tasks=fitted,
                                        clock=clock, family=family)))
    check(next(panels, None) is None, "Unused panels")
    seal("predictions.jsonl", bytes(raw), write)
    seal("prediction_lock.json",
         dict(hashes=source_hashes(HOME, ["panels.json", "predictions.py", "predictions.jsonl"]),
              trained_on=[3, 2], source_for_transfer=3, predictions=11), write)
    print("Predictions", digest("prediction_lock.json"), flush=True)
