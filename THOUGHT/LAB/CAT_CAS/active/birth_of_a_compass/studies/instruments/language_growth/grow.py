"""Evaluate a contradiction-driven learner against fixed and fully expanded languages.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grow.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from hashlib import sha256
import json

from growth_world import HERE, PREVIOUS, ARMS, STABLE, World, require
from language import BASE, POINTS, REPEATS, VALIDATE, degree, readings
from repair import (RECORDS as TWIN_LOG, PRIOR_RECORDS as ORIGINAL_LOG, digest, encode,
                    sources as prior_sources)

PROTOCOL = "c13682699487d26ac83f1b5317b9a31b786c45e92fab18fda2c85124f1335049"
JOURNAL = "7af6b432221f1b614e3601fdc631f07b14eda5f0fac4e93654da3e7d0bd8ed7a"
RECORDS, RESULT = HERE / "records.jsonl", HERE / "results.json"
POLICIES = ("fixed", "early", "full", "wide", "balance")


def sources():
    hashes = {"../"+str((PREVIOUS / name).resolve().relative_to(HERE.parent)): v
              for name, v in prior_sources().items()}
    hashes["../coordinate_repair/records.jsonl"] = digest(TWIN_LOG)
    for name in ("PROTOCOL.md", "language.py", "growth_world.py", "grow.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == PROTOCOL and digest(TWIN_LOG) == JOURNAL,
            "Registration 4a7e8641 or source journal changed")
    return hashes


def run(row, prior):
    w = World(row, prior)
    panels = {name: w.measure(j) for j, name in enumerate(ARMS)}
    return dict(index=row["index"], old=hex(w.old), native=w.native,
                scrambled=w.scrambled, task=w.task, arms=panels), w.receipt()


def truth(row, arm):
    panel = row["arms"][arm]
    if panel["truth"] is None:
        return None, None
    table = int(panel["truth"], 16) ^ int(row["old"], 16)
    chart = row["native" if arm == "native" else "scrambled"]
    target = sum((table >> x & 1) << z for z, x in enumerate(chart))
    # Independent evaluator transform of the entire truth table.
    coeff = [(target >> z) & 1 for z in POINTS]
    for i in range(6):
        for z in POINTS:
            if z & (1 << i):
                coeff[z] ^= coeff[z ^ (1 << i)]
    return target, max((i.bit_count() for i in POINTS if coeff[i]), default=0)


def program(panel, p):
    main = panel["main"]
    if p == "balance":
        return panel["balance"]["poly"]
    if p in ("fixed", "wide"):
        return main["widest" if p == "wide" else "fixed"]
    return main[p]["poly"]


def score(row, name, p, target, order):
    panel, c = row["arms"][name], Counter(devices=1)
    main, faster = panel["main"], panel["balance"]
    queries = faster["queries"] if p == "balance" else main["queries"]
    if p == "early":
        queries = queries[:48]
    c["positions"] = len(queries)
    c["fit_samples"] = REPEATS*len(queries)
    c["validation_samples"] = 0
    if p not in panel["scores"]:
        c["held_before_test"] = 1
        return c
    report = panel["scores"][p]
    poly = program(panel, p)
    c["proposed"] = 1
    c["validation_samples"] = VALIDATE*64
    c["passed"] = int(report["passed"])
    c["terms"] = len(poly)
    c[f"degree_{degree(poly)}"] = 1
    if p in ("early", "full"):
        added = main["early"]["added"] + (main["full"]["added"] if p == "full" else [])
        c["features"] = main[p]["size"]
        c["expanded"] = int(bool(added))
        c["contradictions"] = len(added)
        c["search_sets"] = sum(line[2] for line in added)
    elif p in ("fixed", "wide"):
        c["features"] = len(BASE) if p == "fixed" else len(POINTS)
    if target is None:
        c["unsafe"] = c["passed"]
        return c
    table = readings(poly)
    errors = table ^ target
    remaining = set(POINTS).difference(z for z, _ in queries)
    mask = sum(1 << z for z in remaining)
    c["correct_order"] = int(degree(poly) == order)
    c["wrong_votes"] = sum((ones > 128) != (target >> z & 1) for z, ones in queries)
    c["exact"] = int(not errors)
    c["verified"] = int(not errors and report["passed"])
    c["unsafe"] = int(errors and report["passed"])
    if remaining:
        c["novel"] = len(remaining)
        c["novel_correct"] = len(remaining) - (errors & mask).bit_count()
        c["changed"] = (target & mask).bit_count()
        c["changed_correct"] = (table & target & mask).bit_count()
        c["unchanged_exact"] = int(not (target & mask))
        c["unchanged_correct"] = len(remaining) - (target & mask).bit_count()
        c["unseen_exact"] = int(not (errors & mask))
        c["saved"] = 1
    if p == "early":
        c["reserved_pass"] = int(report["novel_pass"])
        c["ambiguous"] = int(main["early"]["completions"] > 1)
    if "transfer" in report:
        call = report["transfer"]
        c["task_readings"] = call["discovery"]+call["audit"]
        c["task_cost"] = call["cost"]
        if call["choice"] is not None:
            c["right" if tuple(call["choice"]) == tuple(row["task"]) else "wrong"] = 1
    return c


def replay(write=False):
    hashes = sources()
    rows = list(map(json.loads, TWIN_LOG.read_bytes().splitlines()))
    prior = list(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()))
    require([r["index"] for r in rows] == list(range(96)), "Missing setup")
    groups = (*ARMS, "stable")
    counts = {g: {p: Counter() for p in POLICIES} for g in groups}
    forecasts = {g: {b: Counter() for b in ("all", "delayed")} for g in groups}
    lines, logs, keys, totals = [], [], set(), Counter()
    for i, pair in enumerate(zip(rows, prior, strict=True)):
        row, receipt = run(*pair)
        stream_ids = {receipt["seed"]+s for s in receipt["streams"]}
        require(not keys & stream_ids, "Duplicate world stream")
        keys.update(stream_ids)
        logs.append(receipt)
        totals["rows"] += receipt["phase"]["phase_rows"]
        for k in ("reads", "toggles", "packet_bytes"):
            totals[k] += receipt[k]
        for name in ARMS:
            target, order = truth(row, name)
            for p in POLICIES:
                scores = score(row, name, p, target, order)
                counts[name][p].update(scores)
                if name in STABLE:
                    counts["stable"][p].update(scores)
            f = row["arms"][name]["scores"].get("full", {}).get("forecast")
            if f:
                for label in (name, "stable"):
                    for band in ("all", "delayed") if row["task"][1] > 1 else ("all",):
                        forecasts[label][band].update(f)
                        forecasts[label][band]["devices"] += 1
        lines.append(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False))
        if (i+1) % 16 == 0:
            print(i+1, "setups. Native verified", counts["native"]["full"]["verified"],
                  "stable exact", counts["stable"]["full"]["exact"],
                  "sealed passes", counts["sealed"]["full"]["passed"], flush=True)
    raw = ("\n".join(lines)+"\n").encode("ascii")
    data = dict(sha256=hashes, records_sha256=sha256(raw).hexdigest(), results=counts,
                prediction=forecasts, restoration=dict(**totals, streams=len(keys),
                    sample=logs[0], sha256=sha256(encode(logs)).hexdigest()))
    require(hashes == sources(), "Source drift during run")
    for path, value in ((RECORDS, raw), (RESULT, encode(data))):
        if write:
            path.write_bytes(value)
        require(path.read_bytes() == value, f"Replay differs for {path.name}")
    print("Report", digest(RESULT), totals, flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
