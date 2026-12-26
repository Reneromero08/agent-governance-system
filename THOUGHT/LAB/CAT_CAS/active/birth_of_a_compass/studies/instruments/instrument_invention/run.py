"""Replay registration, both search policies, downstream walks and exact checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from device import Device, require
from score import geometry, map_witness, minimum
from search import control, discover, shape, transfer

HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    files = ["PROTOCOL.md", "run.py", "search.py", "score.py", "device.py"]
    files += ["../blind_geometry/" + name + ".py" for name in
              ("blind", "world", "census", "evaluate", "teaching")]
    return {name: digest(HERE / name) for name in files}


def case(k, i, minimum_word, pattern=None, sealed=False):
    seed = 51000 + 1000*k + i
    dev = Device(k, seed, sealed)
    before = dev.basis("search")
    probe = lambda w: dev.probe(w, "search")
    row = dict(seed=seed, old_classes=len(set(before)), wires=dev.wires, bank=dev.bank)
    if k == 1:
        choice, shapes, census = discover(dev.buttons, before, probe)
        row.update(patterns=shapes, census=census,
                   message=shape(choice) if choice is not None else (),
                   queries=sum(sum(c.values()) for c in census.values()))
        other = None
    else:
        choice, schedule = transfer(dev.buttons, before, probe, pattern)
        other = control(dev.buttons, dev.basis("control"), lambda w: dev.probe(w, "control"),
                        pattern, schedule, Random(seed+100000))
        row.update(schedule=schedule, queries=len(schedule), baseline_word=other)
        require(dev.trials["search"] == dev.trials["control"] and
                dev.presses["search"] == dev.presses["control"], "Costs differ")
    # No wiring, held-out answer or walk is consulted above.
    row.update(word=choice, selected=dev.validate(choice), primitives=dev.primitives())
    if k > 1:
        row["baseline"] = dev.validate(other)
    if not sealed:
        witness = map_witness(dev, minimum_word)
        require(dev.validate(witness)["valid"], "Minimum certificate failed replay")
        if row["selected"]["valid"]:
            row["geometry"] = geometry(dev, choice, i)
    row["audit"] = dev.audit()
    return row


def summarize(rows):
    def totals(name):
        return dict(sum((Counter(r["audit"][name]) for r in rows), Counter()))

    def hist(values):
        return dict(sorted(Counter(values).items()))

    walks = [r["geometry"] for r in rows if "geometry" in r]
    logs = [r["audit"]["tape"] for r in rows]
    outcomes = [[r["seed"], r["word"], r["selected"]["valid"],
                 r.get("baseline_word"), r.get("baseline", {}).get("valid"),
                 r.get("geometry", {}).get("passed")] for r in rows]
    return dict(n=len(rows), wins=sum(r["selected"]["valid"] for r in rows),
                exact=sum(r["selected"]["exact_relay"] for r in rows),
                baseline=sum(r.get("baseline", {}).get("valid", False) for r in rows),
                chosen=sum(r["word"] is not None for r in rows),
                primitive_splits=sum(r["primitives"]["split_pairs"] for r in rows),
                asymmetric=hist(r["primitives"]["asymmetric_buttons"] for r in rows),
                lengths=hist(len(r["word"] or ()) for r in rows),
                queries=hist(r["queries"] for r in rows),
                geometry=sum(w["passed"] for w in walks),
                same_old=sum(w["same_old"] for w in walks),
                maps={m: {a: sum(w[m]["correct"][a] for w in walks) for a in "AB"}
                      for m in ("cube", "twin")},
                presses=totals("presses"), trials=totals("trials"),
                logical=dict(sum((Counter(log["logical"]) for log in logs), Counter())),
                phases=sum(log["phase_trials"] for log in logs),
                disturbed=sum(r["audit"]["disturbed"] for r in rows),
                outcomes=outcomes, sample=rows[0], rows_sha256=sha256(encode(rows)).hexdigest())


def replay(write=False):
    before = sources()
    opt = {str(k): minimum(k) for k in (1, 2, 3)}
    data = dict(sha256=before, minimum=opt, arms={})
    messages = []
    for label, k in (("one", 1), ("two", 2), ("three", 3), ("sealed", 3)):
        rows = [case(k, i, opt[str(k)]["word"], None if k == 1 else messages[i],
                     label == "sealed") for i in range(32)]
        report = summarize(rows)
        if k == 1:
            messages = [r["message"] for r in rows]
            report["all_same_census"] = all(r["census"] == rows[0]["census"] for r in rows)
            report["same_unique_pattern"] = all(r["patterns"] == [messages[0]] for r in rows)
        data["arms"][label] = report
        print(label, {field: report[field] for field in
              ("wins", "baseline", "queries", "lengths", "primitive_splits", "geometry")},
              flush=True)
    data["restored"] = sum(sum(a["trials"].values()) for a in data["arms"].values())
    data["phases"] = sum(a["phases"] for a in data["arms"].values())
    require(sources() == before, "Inputs changed during run")
    result = encode(data)
    if write:
        RESULT.write_bytes(result)
    require(RESULT.read_bytes() == result, "Result differs from replay")
    print("Exact replay", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Replace the result")
    group.add_argument("--check", action="store_true", help="Require an exact replay (default)")
    replay(parser.parse_args().write)
