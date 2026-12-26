"""Score one-site timing policies after committing all forecasts from paid observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B inquiry.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter

from timing import DEN, HOME, objective, seal, source_hashes
from decisions import GROUPS, STABLE, WORLDS, finish
from fresh_tape import IDS, randomize, records
from redacted import blind, frozen
from acquire import apply_rule, encode, require, schedule, worlds
from tabulate import score

RESULT = HOME / "results.json"


def matches(choices, word, x):
    # On the split path at exactly four, compare questions without further learning.
    h, test, split = (choices.state[k] for k in (1, 9, 10))
    diff = apply_rule(h, x) ^ word
    a, b = diff >> test & 1, diff >> split & 1
    return dict(n=1, challenge=a, split=b, only_challenge=a*(1-b), only_split=b*(1-a),
                different=int(test != split))


def stream(s, panels, batches, policies, rate):
    spec = schedule(s)
    b, gap, fork = (spec[k] for k in ("b", "gap", "fork"))
    targets = dict(novel=b ^ 2, third=spec["third"])
    width = len(policies)
    table = {key: {p: Counter() for p in policies} for key in GROUPS}
    events = {p: dict(first=None, prompt=False, first80={w: None for w in STABLE}) for p in policies}
    matched = {w: Counter() for w in WORLDS}
    for i in range(96):
        row = next(panels)
        if i < 16:
            continue
        batch = next(batches)
        if i <= fork:
            require(batch == batch[:width]*4, "World label leakage before purchase")
        if i < gap:
            continue
        if i == fork:
            for p, d in zip(policies, batch[:width], strict=True):
                events[p].update(stored=d.state[1], run=d.state[2])
        q, t, coin = row["q"], i-fork, randomize(s, i, rate)
        for a, (w, answer) in enumerate(zip(WORLDS, worlds(row, spec), strict=True)):
            choices = batch[width*a:width*(a+1)]
            group = "gap" if i < fork else w
            for (p, code), d, loss in zip(policies.items(), choices, score(choices, answer, q), strict=True):
                run, top, test, split = (d.state[k] for k in (2, 4, 9, 10))
                active = run >= 5
                testing = objective(code, run, coin) == "challenge"
                at80 = group in STABLE and top == targets[group]
                loss["live"] = loss.pop("parent")
                loss.update(dict(early_uses=int(active and 0 <= t < 5),
                                 standby=int(run >= 0), tests=int(testing),
                                 distinct=int(test != split), distinct_tests=int(testing and test != split),
                                 at80=int(at80)))
                table[group][p].update(loss)
                e = events[p]
                if at80 and e["first80"][group] is None:
                    e["first80"][group] = t
                if group == "return":
                    if t < 10:
                        table["early_return"][p].update(loss)
                    if active and e["first"] is None:
                        e["first"] = t
                        e["prompt"] = e["stored"] == b and e["run"] < 5 and 1 <= t <= 5 and not loss["loss"]
                if group != "gap" and p == "split" and run == 4:
                    matched[w].update(matches(d, answer, row["public"]))
            if i < fork:
                break
    return dict(s=s, **spec, scores=table, events=events, matched=matched)


def evaluate(predictions, write=False):
    policies, fitted, rate = frozen()
    rows, issued = records(), iter(predictions)
    streams = [stream(s, rows, issued, policies, rate) for s in IDS]
    require(next(rows, None) is None and next(issued, None) is None, "Trailing records")
    data = finish(streams, policies, fitted)
    data["hashes"] = source_hashes(HOME, ("tape.json", "blind.json", "buy.py", "inquiry.py",
        "decisions.py", "../challenge_memory/tabulate.py"))
    seal(RESULT, encode(data), write)
    for w in WORLDS:
        print(w, [(p, c["uses"], c["affected"], round(c["brier"], 5), c["at80"])
                   for p, c in data["summary"][w].items()])
    print("Prompt", {p: e["prompt"] for p, e in data["events"].items()})
    print("Timing", data["matched"])
    print("Registered", data["criteria"], flush=True)
    return data


def replay(write=False):
    return evaluate(blind(), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
