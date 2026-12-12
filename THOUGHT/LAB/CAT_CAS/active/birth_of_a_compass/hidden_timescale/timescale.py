"""Score blind delay discovery, intervention forecasts and controls with reproducible traces.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B timescale.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from observer_time import LOOKS, RULES, CUTOFF, RATIO, ONE_STEP, Choice, assess
from time_world import BALANCED, CHECKS, COUNT, CONTROLS, FOCUS, pack, require, setup
from fresh import digest, encode, sources as previous_sources

HERE = Path(__file__).resolve().parent
RESULT, RECORDS = HERE / "results.json", HERE / "records.jsonl"
REGISTERED = "9d8ce8e9b586c2faaa64cde89095abaae7a0b43cd3d2f3b1a0c47079dc7f8067"
FAILED = {str(n): {r: Choice(None, None, 0, 0, 0, None) for r in RULES} for n in LOOKS}


def sources():
    base = HERE.parent / "fresh_outcomes"
    hashes = {"../"+str((base / s).resolve().relative_to(HERE.parent)): v
              for s, v in previous_sources().items() if s != "PROTOCOL.md"}
    for name in ("PROTOCOL.md", "timescale.py", "time_world.py", "observer_time.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == REGISTERED, "Protocol differs from d8f13fe8")
    return hashes


def score(c, k, d, choice):
    h, j, n, cost, above, left = choice
    c["worlds"] += 1
    c["spent"] += cost
    if j is None:
        c["withheld"] += 1
        if n == 0:
            c["setup"] += 1
        elif left is not None:
            c["unresolved_delay"] += 1
            c["remaining"] += left
        else:
            c["multiple_masks" if above > 1 else "no_mask"] += 1
        return
    c["issued"] += 1
    c["reads_issued"] += n
    c["empty" if h == 0 else "nonempty"] += 1
    c["wire_right"] += int(k == h)
    c["delay_right"] += int(d == j)
    c["false_contact"] += int(k == 0 and h != 0)
    c["right" if (k, d) == (h, j) else "wrong"] += 1
    c["harmonic"] += int(k == h and d is not None and j > d and j % d == 0)
    c["five_at_seven"] += int((h, j) == (5, 7))


def summary(c):
    n, a = c["worlds"], c["issued"]
    require(n == a+c["withheld"] and a == c["right"]+c["wrong"], "Decision counts disagree")
    out = {k: c[k] for k in ("worlds", "issued", "right", "wrong", "withheld", "wire_right",
           "delay_right", "harmonic", "false_contact", "empty", "nonempty", "five_at_seven",
           "setup", "multiple_masks", "no_mask", "unresolved_delay", "remaining")}
    out.update(mean_cost=c["spent"]/n, issued_reads=c["reads_issued"]/a if a else None,
               conditional_error=c["wrong"]/a if a else None)
    return out


def labels(row):
    if row["index"] < BALANCED:
        return ("balanced", "delayed") if row["d"] > 1 else ("balanced",)
    return ("focus_"+str(row["d"]),)


def evaluate_forecasts(groups, guesses, trace, choice):
    cost = sum(x.bit_count()+1 for x, _ in trace)
    for c in groups:
        c["full_cost"] += cost
        if not guesses:
            continue
        c["selected"] += 1
        c["selected_cost"] += cost
        c["pairs"] += 128
        for label, lag in (("chosen", choice.delay), ("adjacent", 1), ("double", 2*choice.delay)):
            changes = [trace[t][1] ^ trace[t+lag][1] for t in range(128)]
            c[label] += sum(a == b for a, b in zip(guesses[label], changes, strict=True))
            if label == "chosen":
                c["constant"] += 128-sum(changes)


def validation(c):
    return dict(c, accuracy={k: c[k]/c["pairs"] if c["pairs"] else None
                            for k in ("chosen", "adjacent", "double", "constant")})


def observe(counters, names, history, k, d):
    for n, rules in history.items():
        for rule, choice in rules.items():
            for name in names:
                score(counters[name, n, rule], k, d, choice)


def run_world(i, counters, forecasts, per_delay):
    row, tape, sensor = setup(i)
    k, d = row["k"], row["d"]
    trace = tape.training(k, d) if tape else []
    history = assess(iter(trace)) if tape else FAILED
    observe(counters, labels(row), history, k, d)
    row.update(trace=pack(trace), decisions=history)
    if i < BALANCED:
        for n, rules in history.items():
            score(per_delay[d, n], k, d, rules["joint"])
    if i < CONTROLS:
        all_controls = {}
        row["controls"] = {}
        streams = tape.controls(k) if tape else ((name, []) for name in CHECKS)
        for name, readings in streams:
            ck = k if name in ("flat", "outside") else 0
            cd = None if name == "flat" else 129 if name == "outside" else 7
            choices = assess(iter(readings)) if readings else FAILED
            observe(counters, (name,), choices, ck, cd)
            row["controls"][name] = pack(readings)
            all_controls[name] = choices
        require(tuple(all_controls) == CHECKS, "Incomplete controls")
        row["control_decisions"] = sha256(encode(all_controls)).hexdigest()
    if tape:
        frozen = history["256"]["joint"]
        guesses, validation_trace = tape.validation(k, d, frozen)
        groups = [forecasts[name, "all"] for name in labels(row)]
        if frozen.delay is not None and frozen.mask:
            groups += [forecasts[name, "nonempty"] for name in labels(row)]
        evaluate_forecasts(groups, guesses, validation_trace, frozen)
        row["validation"] = pack(validation_trace)
    log = tape.receipt() if tape else {}
    return row, dict(**log, sensor=sensor)


def replay(write=False):
    before = sources()
    counters, forecasts, per_delay = (defaultdict(Counter) for _ in range(3))
    lines, logs = [], []
    valid = roles = 0
    for i in range(COUNT):
        row, log = run_world(i, counters, forecasts, per_delay)
        valid += int(row["valid"])
        roles += int(row.get("correct_roles", False))
        logs.append(log)
        lines.append(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False))
        if (i+1) % 512 == 0:
            print("Completed", i+1, "worlds", summary(counters["balanced", "256", "joint"]), flush=True)
    records = ("\n".join(lines)+"\n").encode("ascii")
    tables, held = {}, {}
    for (name, n, rule), stats in counters.items():
        tables.setdefault(name, {}).setdefault(n, {})[rule] = summary(stats)
    for (name, group), c in forecasts.items():
        held.setdefault(name, {})[group] = validation(c)
    profile = {str(d): {str(n): [per_delay[d, str(n)][s] for s in ("right", "wrong", "withheld")]
                         for n in LOOKS} for d in range(1, 129)}
    restoration = dict(reads=sum(log.get("reads", 0) for log in logs),
                       toggles=sum(log.get("toggles", 0) for log in logs),
                       rows=sum(log["sensor"]["phase_rows"] for log in logs),
                       sample=logs[0], digest=sha256(encode(logs)).hexdigest())
    data = dict(worlds=COUNT, valid=valid, roles=roles, restoration=restoration, sha256=before,
                thresholds=[CUTOFF, RATIO, ONE_STEP], summary=tables, validation=held,
                delay_profile=profile, records_sha256=sha256(records).hexdigest())
    require(before == sources(), "Code changed during measurement")
    for path, raw in ((RECORDS, records), (RESULT, encode(data))):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay mismatch in {path.name}")
    for name, table in tables.items():
        print(name, [(r["joint"]["right"], r["joint"]["wrong"], r["joint"]["withheld"])
                     for r in table.values()])
    print("Fresh delayed:", held.get("delayed"), "Digest:", digest(RESULT))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
