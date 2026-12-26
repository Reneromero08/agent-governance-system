"""Measure expansion, cost, wrong answers and transfer on paired fresh streams.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B expand.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from range_policy import GATE, LOOKS, POLICIES, SCREEN, VERIFY
from range_world import COUNT, PANELS, Panel, require, setup
from timescale import digest, encode, sources as upstream_sources


HERE = Path(__file__).resolve().parent
RESULT, RECORDS = HERE / "results.json", HERE / "records.jsonl"
PROTOCOL = "639bc3c2aa3369dd6a3560424bf5326fad61edc34608425425aff2e013abf4fb"


def sources():
    base = HERE.parent / "hidden_timescale"
    hashes = {"../"+str((base / name).resolve().relative_to(HERE.parent)): value
              for name, value in upstream_sources().items() if name != "PROTOCOL.md"}
    for name in ("PROTOCOL.md", "range_policy.py", "range_world.py", "expand.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == PROTOCOL, "Protocol differs from b4d8df73")
    return hashes


def score(c, band, actual, out):
    c["worlds"] += 1
    if out is None:
        c["held"] += 1
        c["failed_setup"] += 1
        return
    for key in ("discovery", "read_cost", "audit_reads", "exact", "grouped", "audit_words", "refusals"):
        c[key] += out[key]
    c["extra_bands"] += len(out["bands"])-1
    c["available"] += int(band < 3 and band in out["bands"])
    first = next((s for s in out["steps"] if s["added"]), None)
    if first:
        c["expanded"] += 1
        c[f"expanded_{first['n']}"] += 1
        c["first_contains_truth"] += int(band in first["added"])
    proposals = [s["proposal"] for s in out["steps"] if s["proposal"] is not None]
    c["challenged"] += int(bool(proposals))
    c["retried"] += int(len(proposals) == 2)
    c["bad_first"] += int(bool(proposals) and proposals[0] != actual)
    choice = out["choice"]
    if choice is None:
        c["held"] += 1
        return
    good = choice == actual
    c["right" if good else "wrong"] += 1
    c["corrected"] += int(good and len(proposals) == 2)
    c["empty"] += int(choice[0] == 0)
    c["bad_wiring"] += int(choice[0] != actual[0])
    c[f"issued_{out['discovery']}"] += 1


def summary(c):
    keys = ("worlds", "right", "wrong", "held", "failed_setup", "expanded", "first_contains_truth",
            "available", "challenged", "retried", "refusals", "corrected", "bad_first", "empty", "bad_wiring")
    n = c["worlds"]
    require(c["right"]+c["wrong"]+c["held"] == n, "Decision counts")
    out = {k: c[k] for k in keys}
    for name in ("expanded", "issued"):
        out[name+"_at"] = [c[f"{name}_{look}"] for look in LOOKS]
    costs = {k: c[k] for k in ("discovery", "read_cost", "audit_reads", "exact", "grouped",
                                "audit_words", "extra_bands")}
    costs["readings"] = costs["audit_reads"] + costs["discovery"]
    costs["word_passes"] = costs["exact"] + costs["grouped"] + costs["audit_words"]
    out["total"] = costs
    out["mean"] = {k: v/n for k, v in costs.items()}
    return out


def score_world(i, records, transfer):
    meta, tape, sensors = setup(i)
    row = dict(**meta, panels={})
    for band, name in enumerate(PANELS):
        actual = (meta["k"], meta["base"]+128*band if band < 3 else None)
        labels = [name, "all"]
        if band in (1, 2):
            labels += ["long", "long_changing" if meta["changing"] else "long_steady"]
        if band < 3:
            labels.append("structured")
        panel = Panel(meta, tape, band).measure() if tape else None
        for label in labels:
            for policy in POLICIES:
                score(records[label, policy], band, actual, panel["policies"][policy] if panel else None)
            if panel and panel["validation"]:
                transfer[label].update({k: v for k, v in panel["validation"].items() if k != "sha256"})
                transfer[label]["selected"] += 1
        if panel:
            # Keep the adaptive path, every policy's choice, and the digest of all
            # purchases. A full replay regenerates every challenge and cost.
            row["panels"][name] = dict(adaptive=panel["policies"]["adaptive"],
                choices=[panel["policies"][p]["choice"] for p in POLICIES],
                validation=panel["validation"], trace=panel["discovery_sha256"],
                sha256=sha256(encode(panel)).hexdigest())
    receipt = dict(sensor=sensors, **(tape.receipt() if tape else {}))
    return row, receipt


def table(records):
    return {label: {policy: summary(records[label, policy]) for policy in POLICIES}
            for label in sorted({n for n, _ in records})}


def replay(write=False):
    before = sources()
    totals, transfer = defaultdict(Counter), defaultdict(Counter)
    rows, logs = [], []
    valid = roles = 0
    for i in range(COUNT):
        row, log = score_world(i, totals, transfer)
        rows.append(json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False))
        logs.append(log)
        valid += int(row["valid"])
        roles += int(row.get("correct_roles", False))
        if (i+1) % 128 == 0:
            print(i+1, {name: [totals[name, "adaptive"][s] for s in ("expanded", "right", "wrong", "held")]
                        for name in PANELS}, flush=True)
    records = ("\n".join(rows)+"\n").encode("ascii")
    receipt = dict(reads=sum(log.get("reads", 0) for log in logs),
                   toggles=sum(log.get("toggles", 0) for log in logs),
                   rows=sum(log["sensor"]["phase_rows"] for log in logs),
                   sample=logs[0], digest=sha256(encode(logs)).hexdigest())
    totals = table(totals)
    validation = {k: dict(v, accuracy=v["chosen"]/v["pairs"], adjacent=v["one"]/v["pairs"])
                  for k, v in transfer.items()}
    data = dict(setups=COUNT, valid=valid, roles=roles, restoration=receipt,
                records_sha256=sha256(records).hexdigest(), sha256=before,
                thresholds=[GATE, SCREEN, VERIFY], summary=totals, validation=validation)
    require(before == sources(), "Source changed")
    for path, raw in ((RECORDS, records), (RESULT, encode(data))):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Different replay for {path.name}")
    for name in POLICIES:
        v = totals["all"][name]
        print(name, v["right"], v["wrong"], v["held"], v["mean"])
    print(validation.get("long"), digest(RESULT))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
