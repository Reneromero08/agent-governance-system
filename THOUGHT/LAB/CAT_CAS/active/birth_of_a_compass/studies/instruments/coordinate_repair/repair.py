"""Measure frozen repairs on new comparisons, matched controls and an independent task.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B repair.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from hashlib import sha256
import json

from correction import CHECK, POLICIES, RESERVE, propose, validate
from repair_world import ARMS, HERE, PRIOR, STABLE, Bench, downstream
from device import require
from invent import RECORDS as PRIOR_RECORDS, digest, encode, sources as prior_sources


RESULT, RECORDS = HERE / "results.json", HERE / "records.jsonl"
PROTOCOL = "9b16e073e5264885a3d5a2fd1d211edc345ce06e7988fdd42b31666fecf8f146"
JOURNAL = "10909be18a5e11a5f5a1e3d1739dec12821e6202dbfe8e3f2c133cfe7659fb0a"


def sources():
    hashes = {"../"+str((PRIOR / name).resolve().relative_to(HERE.parent)): value
              for name, value in prior_sources().items()}
    hashes["../coordinate_invention/records.jsonl"] = digest(PRIOR_RECORDS)
    for name in ("PROTOCOL.md", "correction.py", "repair_world.py", "repair.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == PROTOCOL and digest(PRIOR_RECORDS) == JOURNAL,
            "Protocol 4487a601 or original journal has changed")
    return hashes


def run(record):
    b = Bench(record)
    panels = {}
    for branch, arm in enumerate(ARMS):
        proposals = {p: propose(p, b.support, b.old, b.buyer(branch)) for p in POLICIES}
        # No more fitting. Only now draw the reserved samples.
        check = b.verify(branch)
        for table, log in proposals.values():
            if table is None:
                log["passed"] = False
                continue
            require((table ^ b.old) & b.support == 0, "Overwrote familiar predictions")
            log.update(validate(table, b.support, check))
        if arm in STABLE:
            downstream(b, branch, proposals)
        # Truth is read only by the evaluator.
        target = b.target(branch)
        for table, log in proposals.values():
            if table is not None and target is not None:
                log["errors"] = (target ^ table).bit_count()
                log["holdout_errors"] = sum((target ^ table) >> b.words[z] & 1 for z in RESERVE)
        panels[arm] = dict(truth=hex(target) if target is not None else None,
                           policies={p: log for p, (_, log) in proposals.items()})
    return dict(index=record["index"], old=hex(b.old), chart=b.words, task=b.task,
                arms=panels), b.receipt()


def measure(counts, forecasts, row):
    for arm, record in row["arms"].items():
        for p, log in record["policies"].items():
            for label in (arm, "stable" if arm in STABLE else "negative", "all"):
                c = counts[label][p]
                c["devices"] += 1
                c["fit_samples"] += log["paid"]
                c["confirmations"] += int("confirm" in log["votes"])
                c["witnesses"] += int(bool(log["witness"]))
                c["proposed"] += int("table" in log)
                c["verification_samples"] += len(log.get("hits", []))*CHECK
                c["passed"] += int(log["passed"])
                c["exact"] += int(log.get("errors") == 0)
                c["verified_exact"] += int(log["passed"] and log.get("errors") == 0)
                c["unsafe"] += int(log["passed"] and (arm not in STABLE or log.get("errors") != 0))
                c["nonlinear"] += int(log["passed"] and bool(log.get("products")))
                c["right"] += 0
                c["wrong"] += 0
                if "table" in log:
                    c[f"products_{len(log['products'])}"] += 1
                    if arm in STABLE:
                        c["reserve"] += len(RESERVE)
                        c["correct_reserve"] += len(RESERVE)-log["holdout_errors"]
                if "transfer" in log:
                    task = log["transfer"]
                    c["task_cost"] += task["cost"]
                    c["task_readings"] += task["discovery"]+task["audit"]
                    if task["choice"] is not None:
                        c["right" if tuple(task["choice"]) == tuple(row["task"]) else "wrong"] += 1
            if "forecast" in log:
                require(p == "selective", "Unexpected forecast")
                for cohort in (arm, "stable"):
                    for band in ("all", "delayed") if row["task"][1] > 1 else ("all",):
                        totals = forecasts[cohort][band]
                        totals["devices"] += 1
                        totals.update(log["forecast"])


def replay(write=False):
    hashes = sources()
    rows = list(map(json.loads, PRIOR_RECORDS.read_bytes().splitlines()))
    require([r["index"] for r in rows] == list(range(96)), "Unexpected source cohort")
    counts = {k: {p: Counter() for p in POLICIES} for k in (*ARMS, "stable", "negative", "all")}
    forecasts = {k: {b: Counter() for b in ("all", "delayed")} for k in (*STABLE, "stable")}
    totals, seen, logs, lines = Counter(), set(), [], []
    for i, prior in enumerate(rows):
        row, receipt = run(prior)
        keys = {receipt["seed"]+k for k in receipt["streams"]}
        require(not keys & seen, "Repeated random stream across setups")
        seen.update(keys)
        totals["rows"] += receipt["phase"]["phase_rows"]
        for k in ("reads", "toggles", "packet_bytes"):
            totals[k] += receipt[k]
        logs.append(receipt)
        measure(counts, forecasts, row)
        lines.append(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False))
        if (i+1) % 16 == 0:
            print(i+1, "setups. Verified originals", counts["original"]["selective"]["verified_exact"],
                  "joint", counts["original"]["selective"]["right"],
                  "negative passes", counts["negative"]["selective"]["passed"], flush=True)
    raw = ("\n".join(lines)+"\n").encode("ascii")
    data = dict(sha256=hashes, records_sha256=sha256(raw).hexdigest(), results=counts,
                prediction=forecasts, restoration=dict(**totals, streams=len(seen),
                sample=logs[0], sha256=sha256(encode(logs)).hexdigest()))
    require(hashes == sources(), "Source drift during measurement")
    for path, value in ((RECORDS, raw), (RESULT, encode(data))):
        if write:
            path.write_bytes(value)
        require(value == path.read_bytes(), f"Replay differs for {path.name}")
    print("Report", digest(RESULT), totals, flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
