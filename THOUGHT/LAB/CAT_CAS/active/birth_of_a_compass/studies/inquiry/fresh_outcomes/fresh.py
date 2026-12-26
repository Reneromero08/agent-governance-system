"""Score randomized trials, diagnose controls and freeze predictions on new event pairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fresh.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from observer_fresh import BUDGETS, RULES, THRESHOLD, Decision, assess, compatible
from fresh_world import ALL, INFORMATIVE, PROXY, STREAMS, one, prior, require, unpack, validate
from routes import sources as route_sources
from run import digest, encode


HERE = Path(__file__).resolve().parent
RECORDS, RESULT = HERE / "records.jsonl", HERE / "results.json"


def sources():
    data = {"../"+str((HERE.parent / "independent_routes" / name).resolve().relative_to(HERE.parent)): h
            for name, h in route_sources().items() if name != "PROTOCOL.md"}
    for name in ("PROTOCOL.md", "fresh.py", "fresh_world.py", "observer_fresh.py"):
        data[name] = digest(HERE / name)
    return data


def score(c, truth, choice):
    k, paid, n, reason = choice
    c["worlds"] += 1
    c["units"] += paid
    c["observations"] += n
    c[reason] += 1
    if k is None:
        c["withheld"] += 1
        return
    c["right" if k == truth else "wrong"] += 1
    c["nonempty" if k else "empty"] += 1
    c["hit_units"] += paid
    c["hit_n"] += n
    c["mask5"] += int(k == PROXY)
    c["false_contact"] += int(k != 0 and truth == 0)
    c["false_empty"] += int(k == 0 and truth != 0)


def report(c):
    n, hits = c["worlds"], c["identified"]
    require(n == hits+c["withheld"] and hits == c["right"]+c["wrong"], "Bad accounting")
    out = {k: c[k] for k in ("worlds", "right", "wrong", "withheld", "tie", "cap", "setup",
                              "nonempty", "empty", "false_contact", "false_empty", "mask5")}
    out.update(mean_cost=c["units"]/n, mean_reads=c["observations"]/n,
               issued_cost=c["hit_units"]/hits if hits else None,
               issued_reads=c["hit_n"]/hits if hits else None,
               conditional_error=c["wrong"]/hits if hits else None)
    return out


def validate_pairs(c, trace, prediction):
    pairs = unpack(trace)
    c["evaluation_cost"] += sum(1+x.bit_count() for x, _ in pairs)
    if prediction is None:
        return
    c["selected_worlds"] += 1
    for guess, (_, y), (_, z) in zip(prediction, pairs[::2], pairs[1::2], strict=True):
        c["pairs"] += 1
        c["correct"] += int(guess == y ^ z)
        c["constant_correct"] += int(y == z)


def evaluate(row, bench, counters, by_mask, evaluation):
    frozen = {}
    history = {}
    for name in STREAMS:
        truth = row["truth"] if name in (*INFORMATIVE, "flat") else 0
        if row["valid"]:
            table = assess(unpack(row["panels"][name]))
        else:
            table = {str(b): {m: Decision(None, 0, 0, "setup") for m in RULES} for b in BUDGETS}
        history[name] = table
        for budget, decisions in table.items():
            for rule, decision in decisions.items():
                require(decision.cost <= int(budget), "Over budget")
                score(counters[name, budget, rule], truth, decision)
        choice = table["128"]["mixture"]
        frozen[name] = choice
        if name == "proxy":
            require({0, PROXY} <= set(compatible(choice, allow_proxy=True)), "Discarded twin")
        if name in INFORMATIVE:
            score(by_mask[name, truth], truth, choice)
            baseline = prior(row["old"][name]) if row["valid"] else Decision(None, 0, 0, "setup")
            score(counters[name, "16", "old"], truth, baseline)
    row.update(primary=frozen, decisions_sha256=sha256(encode(history)).hexdigest())
    if not row["valid"]:
        return bench
    log = validate(row, bench, frozen)
    for name in INFORMATIVE:
        trace, prediction = row["validation"][name]
        validate_pairs(evaluation[name, "all_issued"], trace, prediction)
        if frozen[name].mask:
            validate_pairs(evaluation[name, "nonempty"], trace, prediction)
    return log


def replay(write=False):
    before = sources()
    require(before["PROTOCOL.md"] == "2d012485ae26c0a4dc50f96d6d5f563a6ba64c4665e606c629baba92eff0d3cf",
            "Design differs from 75ef1078")
    counters, by_mask, evaluation = (defaultdict(Counter) for _ in range(3))
    journal, logs = [], []
    valid = roles = 0
    for index in range(8*len(ALL)):
        row, bench = one(index)
        logs.append(evaluate(row, bench, counters, by_mask, evaluation))
        journal.append(json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False))
        valid += int(row["valid"])
        roles += int(row.get("learned") == row["roles"])
        if (index+1) % 406 == 0:
            print("Completed", index+1, "fresh worlds", flush=True)
    summary = {k: {} for k in STREAMS}
    for (name, budget, rule), c in counters.items():
        summary[name].setdefault(budget, {})[rule] = report(c)
    validation = {k: {} for k in INFORMATIVE}
    for (name, group), c in evaluation.items():
        validation[name][group] = dict(c, accuracy=c["correct"]/c["pairs"] if c["pairs"] else None,
                                      constant=c["constant_correct"]/c["pairs"] if c["pairs"] else None)
    records = ("\n".join(journal)+"\n").encode("ascii")
    restoration = dict(sample=logs[0], digest=sha256(encode(logs)).hexdigest(),
                       reads=sum(r.get("reads", 0) for r in logs),
                       toggles=sum(r.get("toggles", 0) for r in logs),
                       rows=sum(r["sensor"]["phase_rows"] for r in logs))
    data = dict(worlds=len(logs), valid=valid, roles=roles, threshold=THRESHOLD, sha256=before,
                summary=summary, validation=validation, restoration=restoration,
                masks={name: {str(k): report(by_mask[name, k]) for k in range(8)}
                       for name in INFORMATIVE}, records_sha256=sha256(records).hexdigest())
    require(before == sources(), "Sources changed")
    for path, raw in ((RECORDS, records), (RESULT, encode(data))):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay mismatch at {path.name}")
    for name, budgets in summary.items():
        print(name, [(b, v["mixture"]["right"], v["mixture"]["wrong"], v["mixture"]["withheld"])
                     for b, v in budgets.items() if "mixture" in v])
    for name in INFORMATIVE:
        print(name, validation[name]["nonempty"])
    print("Report", digest(RESULT))
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(cli.parse_args().write)
