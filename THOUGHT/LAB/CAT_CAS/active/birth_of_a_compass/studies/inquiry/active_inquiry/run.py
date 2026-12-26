"""Replay the registered blind choices and both potential purchases for each seed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from census import census
from experiment import BUDGETS, PRIMARY, one, require


HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"
RECORDS = HERE / "records.jsonl"
FIELDS = ("mask", "cut", "ties", "recovered", "transfer", "loss", "ask")
SEEDS = tuple(1310000 + 100*i for i in range(256))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {s: digest(HERE / s) for s in ("PROTOCOL.md", "inquiry.py", "experiment.py",
            "census.py", "run.py", "../prediction_control/apparatus.py",
            "../prediction_control/forecast.py", "../prediction_control/evaluate.py",
            "../prediction_control/control.py", "../independent_instruments/switches.py",
            "../independent_instruments/worlds.py", "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def compact(row):
    panels = [[[[s[f] for f in FIELDS] for s in pair] for pair in arm]
              for arm in row["purchases"]]
    return (json.dumps(dict(row, purchases=panels), sort_keys=True, separators=(",", ":"),
                       allow_nan=False)+"\n").encode("ascii")


def summarize(items, weight=1):
    return dict(recovered=sum(s["recovered"] for s in items)*weight,
                transfer=sum(s["transfer"] for s in items)*weight,
                ties=sum(s["ties"] > 1 for s in items)*weight,
                wrong_unique=sum(s["ties"] == 1 and not s["recovered"] for s in items)*weight,
                another_request=sum(s["ask"] is not None for s in items)*weight,
                loss=round(sum(s["loss"] for s in items)/len(items), 10))


def compare(rows, index):
    arms = {k: [] for k in ("compass", "other", "rank", "far", "uniform", "shuffled")}
    changes = []
    for row in rows:
        d = row["decision"]
        req = d["request"]
        choices = [p[index] for p in row["purchases"]]
        arms["uniform"].extend(c[0] for c in choices)
        for arm in ("rank", "far"):
            arms[arm].append(choices[d[arm]][0])
        arms["other"].append(choices[1-req][0] if req is not None else row["before"])
        arms["compass"].append(choices[req][0] if req is not None else row["before"])
        arms["shuffled"].append(choices[req][1] if req is not None else row["before"])
        c = arms["compass"][-1]
        changes.append(2*c["recovered"] - sum(p[0]["recovered"] for p in choices))
    results = {k: summarize(v, .5 if k == "uniform" else 1) for k, v in arms.items()}
    results["paired"] = dict(improved=sum(x > 0 for x in changes),
                             worsened=sum(x < 0 for x in changes),
                             unchanged=changes.count(0),
                             accuracy_gain=sum(changes)/(2*len(changes)),
                             loss_reduction=round(results["uniform"]["loss"] -
                                                  results["compass"]["loss"], 10))
    return results


def decisions(rows):
    d = [r["decision"] for r in rows]
    return dict(worlds=len(rows), ambiguous=sum(len(x["models"]) > 1 for x in d),
                declined=sum(x["request"] is None for x in d),
                accepted=sum(r["decision"]["singles"][r["useful"]] for r in rows),
                refused=sum(not r["decision"]["singles"][1-r["useful"]] for r in rows),
                same_rank=sum(x["request"] == x["rank"] for x in d),
                first_useful=sum(r["useful"] == 0 for r in rows),
                **{name: sum(r["decision"][name] == r["useful"] for r in rows)
                   for name in ("request", "rank", "far")})


def replay(write=False):
    initial = sources()
    exact = census()
    rows, logs = [], []
    for seed in SEEDS:
        row, receipt = one(seed)
        rows.append(row)
        logs.append(receipt)
    outcomes = {str(n): compare(rows, i) for i, n in enumerate(BUDGETS)}
    journal = b"".join(compact(r) for r in rows)
    data = dict(sha256=initial, population=exact, selection=decisions(rows), primary=PRIMARY,
                before=summarize([r["before"] for r in rows]), outcomes=outcomes,
                schema=dict(fields=FIELDS, panels=["menu index", BUDGETS, ["clean", "shuffled"]]),
                records_sha256=sha256(journal).hexdigest(), cache_sample=logs[0],
                cache_sha256=sha256(encode(logs)).hexdigest(),
                sensor_rows=sum(d["phase_rows"] for d in logs),
                old_phase_trials=sum(d["original"]["phase_trials"] for d in logs))
    require(sources() == initial, "Inputs changed during run")
    for path, raw in ((RESULT, encode(data)), (RECORDS, journal)):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay changed {path.name}")
    print("Menus", exact, "\nSelection", data["selection"])
    for n, arm in outcomes.items():
        print(n, "correct (compass/uniform/other/rank/far/shuffle)",
              *(arm[m]["recovered"] for m in ("compass", "uniform", "other", "rank", "far",
                                               "shuffled")), "wrong unique", arm["compass"]["wrong_unique"])
    print("Primary", outcomes[str(PRIMARY)]["paired"], "replay", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Save the report and journal")
    flags.add_argument("--check", action="store_true", help="Require byte-exact replay (default)")
    replay(parser.parse_args().write)
