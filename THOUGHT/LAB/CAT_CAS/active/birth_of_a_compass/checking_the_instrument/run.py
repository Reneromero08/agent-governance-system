"""Measure false declarations of impossibility, bad links and the price of checking them.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from bench import ALL, PASSIVE, TRACES, one, require


HERE = Path(__file__).resolve().parent
RESULT, RECORDS = HERE / "results.json", HERE / "records.jsonl"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {s: digest(HERE / s) for s in ("PROTOCOL.md", "audit_policy.py", "bench.py", "run.py",
            "../hidden_groups/laboratory.py", "../hidden_groups/observer.py",
            "../self_calibration/calibration.py", "../self_calibration/groups.py",
            "../when_to_stop/exact_paths.py", "../when_to_stop/stopping.py",
            "../when_to_stop/trials.py", "../active_inquiry/experiment.py",
            "../active_inquiry/inquiry.py", "../prediction_control/apparatus.py",
            "../prediction_control/forecast.py", "../prediction_control/evaluate.py",
            "../prediction_control/control.py", "../independent_instruments/switches.py",
            "../independent_instruments/worlds.py", "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def sound(row, pair):
    if pair is None:
        return not row["mixed"]
    i, j = pair
    return row["groups"][i] == row["groups"][j] and row["roles"][i] != row["roles"][j]


def structural(rows, name):
    counts = Counter()
    sizes = Counter()
    for row in rows:
        if not row["valid"]:
            counts["setup"] += 1
            continue
        kind, pair, size, fits = row["audits"][name]
        counts[kind] += 1
        counts["truth_survives"] += fits
        sizes[size] += 1
        if kind in ("link", "no_link"):
            counts["correct" if sound(row, pair) else
                   ("false_refusal" if pair is None else "false_link")] += 1
    return dict(n=len(rows), counts=dict(counts), family_sizes=dict(sizes))


def forecast(rows, method, panel=None):
    reasons, counts = Counter(), Counter()
    loss = 0.
    for row in rows:
        if not row["valid"]:
            reasons["setup"] += 1
            counts["withheld"] += 1
            loss += 1
            continue
        answer, cost, reason, pair = (row["alone"] if method == "alone" else
                                      row["outcomes"][panel][method])
        counts["cost"] += cost
        reasons[reason] += 1
        if reason == "no_link":
            counts["false_refusals"] += int(row["mixed"])
        if pair is not None:
            counts["bad_pairs"] += int(not sound(row, pair))
        if answer is None:
            counts["withheld"] += 1
            loss += 1
        else:
            hit, transfer, error = row["scores"][answer]
            counts["right"] += hit
            counts["wrong"] += 1-hit
            counts["transfer"] += transfer
            loss += error
    n = len(rows)
    return dict(n=n, right=counts["right"], wrong=counts["wrong"], withheld=counts["withheld"],
                bad_pairs=counts["bad_pairs"], false_refusals=counts["false_refusals"],
                transfer=counts["transfer"], reasons=dict(reasons),
                mean_cost=round(counts["cost"]/n, 6) if n else None,
                loss=round(loss/n, 10) if n else None)


def check_panel(rows, panel):
    outcomes = {k: Counter() for k in ("false_refusal", "valid_refusal", "false_link", "valid_link")}
    first_stop = Counter()
    common = Counter()
    errors = []
    for r in rows:
        if not r["valid"]:
            continue
        result = r["outcomes"][panel]
        pair = result["passive"][3]
        label = ("valid" if sound(r, pair) else "false") + ("_refusal" if pair is None else "_link")
        verdict, _, _, cost = result["full"]
        require(cost == 128, "Full structural budget")
        outcomes[label][verdict] += 1
        if pair is None:
            first_stop[result["stop"]] += 1
            if label == "false_refusal":
                errors.append(r)
                if panel == "split":
                    common[r["common"][0]] += 1
    return dict(review=outcomes, no_link_at=first_stop, common_on_false_refusal=common,
                passive=forecast(rows, "passive", panel), trigger=forecast(rows, "trigger", panel),
                rescue=forecast(errors, "trigger", panel))


def summarize(rows, logs):
    mixed = [r for r in rows if r["mixed"]]
    pure = [r for r in rows if not r["mixed"]]
    summaries = {k: check_panel(rows, k) for k in PASSIVE + ("split",)}
    audits = {t: structural(rows, t) for t in TRACES}
    alone = {k: forecast(rs, "alone") for k, rs in (("all", rows), ("mixed", mixed), ("pure", pure))}
    complete = [log for log in logs if len(log) == 8]
    for log in complete:
        for obj in log + [log[0]["original"]]:
            require(obj["pre"] == obj["post"], "Unrestored readout")
    return dict(n=len(rows), valid=len(complete), classified=sum(r.get("learned") == r["roles"] for r in rows),
                mixed=len(mixed), pure=len(pure), audits=audits, panels=summaries, alone=alone,
                twins=len(complete), opposed=sum(r["valid"] and r["mixed"] for r in rows),
                restoration=dict(sample=logs[0], sha256=sha256(encode(logs)).hexdigest(),
                                 toggles=sum(item.get("toggles", 0) for log in logs for item in log),
                                 phase_rows=sum(log[0]["phase_rows"] for log in logs),
                                 pulse_cells=sum(item.get("cells", 0) for log in logs for item in log)))


def replay(write=False):
    initial = sources()
    require(initial["PROTOCOL.md"] == "39dd87357ce3c1a677d0e1a3ca56e39d47382ba0141782a8e98d221a142b80f9",
            "Different design from 6de941ca")
    rows, logs = [], []
    for index in range(4*len(ALL)):
        row, log = one(index)
        rows.append(row)
        logs.append(log)
    data = summarize(rows, logs)
    records = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n"
                      for r in rows).encode("ascii")
    data.update(sha256=initial, records_sha256=sha256(records).hexdigest())
    require(sources() == initial, "Input changed during run")
    for path, raw in ((RESULT, encode(data)), (RECORDS, records)):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay differs at {path.name}")
    print("Worlds / roles / opposite twins", data["n"], data["classified"], data["opposed"])
    for key, review in data["panels"].items():
        print(key, "full audit", review["review"], "triggered rescue", review["rescue"]["right"])
    for key, audit in data["audits"].items():
        print(key, audit["counts"])
    print("Intervention alone", data["alone"]["all"], digest(RESULT))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Save evidence from the registered run")
    flags.add_argument("--check", action="store_true", help="Require exact replay (default)")
    replay(parser.parse_args().write)
