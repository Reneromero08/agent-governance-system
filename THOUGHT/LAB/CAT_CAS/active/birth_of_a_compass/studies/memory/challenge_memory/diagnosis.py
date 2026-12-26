"""Post hoc checks of error sources, switch timing and live identification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnosis.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
import json
from statistics import median

from acquire import HERE, encode, require, seal
from questions import ACTIONS, POLICIES, source_hashes
from tabulate import SCALE, WORLDS


def decompose(world, baseline, method):
    n = sum(s[baseline]["n"] for s in world)
    scale = 16*SCALE*n

    def delta(key):
        return sum(s[method][key]-s[baseline][key] for s in world)

    parent, total = delta("parent"), delta("loss")
    return dict(live_change=parent/scale, archive_change=(total-parent)/scale,
                net_change=total/scale, denominator=scale)


def diagnose(write=False):
    data = json.loads((HERE / "results.json").read_bytes())
    actions = list(map(json.loads, ACTIONS.read_bytes().splitlines()))
    report = {}
    for k, world in enumerate(WORLDS[1:], 1):
        table = [s["scores"][world] for s in data["streams"]]
        report[world] = {}
        for offset, name in enumerate(POLICIES):
            uses = Counter()
            reach, censored, high = [], [], 0
            for s in data["streams"]:
                base = 80*(s["s"]-1500)-16
                history = [actions[base+i][4*k+offset] for i in range(s["fork"], 96)]
                uses.update(t for t, state in enumerate(history) if state[2] >= 5)
                if world != "shuffle":
                    replacement = s["b"] ^ 2 if world == "novel" else s["third"]
                    confident = [t for t, state in enumerate(history) if state[4] == replacement]
                    high += len(confident)
                    if confident:
                        reach.append(confident[0])
                    else:
                        censored.append(s["s"])
            early = sum(uses[t] for t in range(5))
            require(sum(uses.values()) == data["summary"][world][name]["uses"], "Uses differ")
            item = dict(errors=decompose(table, "uniform", name),
                        before_five=early, thereafter=sum(uses.values())-early,
                        by_age={str(t): count for t, count in uses.items()})
            if world != "shuffle":
                item.update(at80=high, streams_at80=len(reach), censored=censored,
                            median_delay_if_reached=median(reach) if reach else None,
                            within_ten=sum(t <= 10 for t in reach))
            report[world][name] = item
    sources = source_hashes(HERE, ("results.json", "actions.jsonl", "diagnosis.py"))
    seal(HERE / "diagnosis.json", encode(dict(status="exploratory", hashes=sources,
                                           controls=report)), write)
    for world, values in report.items():
        print(world, values["challenge"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    diagnose(parser.parse_args().write)
