"""Replay the shared-control census, attachment tests, transfer panel and twins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from routing import ALL_FACES, LAYOUTS, LOCAL, TASK, admissible, cost, distance, search, word
from apparatus_routes import ALL, Trial, require
from evaluate_routes import Scores, stable, transfer
from run import digest, encode, sources as audit_sources


HERE = Path(__file__).resolve().parent
RECORDS, RESULT = HERE / "records.jsonl", HERE / "results.json"
BASE = HERE.parent / "checking_the_instrument"


def sources():
    local = {s: digest(HERE / s) for s in ("PROTOCOL.md", "routing.py", "apparatus_routes.py",
                                          "evaluate_routes.py", "routes.py")}
    upstream = {str((BASE / s).resolve().relative_to(HERE.parent)): h
                for s, h in audit_sources().items() if s != "PROTOCOL.md"}
    upstream["checking_the_instrument/prefix.py"] = digest(BASE / "prefix.py")
    return {**local, **{"../"+name: h for name, h in upstream.items()}}


def code_check(commands, census):
    n = len(commands)
    trials = 0
    for k in range(8):
        for sign in (0, (1 << n)-1):
            for error in [0] + [1 << j for j in range(n)]:
                trace = word(commands, k) ^ sign ^ error
                require(admissible(commands, trace) == {k}, "Ambiguous code")
                trials += 1
    return dict(commands=commands, census=census, distance=distance(commands), tested=trials,
                costs=[cost(commands, r) for r in (TASK, LOCAL, ALL_FACES)])


def replay(write=False):
    initial = sources()
    require(initial["PROTOCOL.md"] == "7488c2b06123deb5f6d54bc857d8932bfc6f1bdf1d29a5ff9b921ef8de38f772",
            "Design differs from 93ff3999")
    cmd, census = search()
    data = dict(sha256=initial, code=code_check(cmd, census), layouts=LAYOUTS)
    print(data["code"], flush=True)
    lines = []
    for name, procedure, indices in (("stable", stable, range(4*len(ALL))),
                                     ("transfer", transfer, range(4*len(ALL), 5*len(ALL)))):
        logs, counts, scores = [], Counter(), Scores()
        for index in indices:
            t = Trial(index, cmd)
            procedure(t, counts, scores)
            row, log = t.finish()
            logs.append(log)
            counts["worlds"] += 1
            counts["mixed_worlds"] += int(t.mixed)
            counts["correct_roles"] += int(row.get("learned") == row["roles"])
            counts["valid"] += int(t.valid)
            lines.append(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")))
        ledger = dict(receipts_sha256=sha256(encode(logs)).hexdigest(), sample=logs[0],
                      toggles=sum(r["toggles"] for r in logs),
                      rows=sum(r["sensor"]["phase_rows"] for r in logs))
        data[name] = dict(counts=counts, scores=scores.summary(), restoration=ledger)
        print(name, dict(counts), flush=True)
        for method, record in data[name]["scores"].items():
            print(method, record["right"], record["wrong"], record["withheld"],
                  "false negatives", record["false_refusals"], "cost", record["mean_cost"])
    records = ("\n".join(lines)+"\n").encode("ascii")
    data.update(records_sha256=sha256(records).hexdigest())
    require(initial == sources(), "Inputs changed during replay")
    for path, raw in ((RECORDS, records), (RESULT, encode(data))):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay mismatch for {path.name}")
    print("Report", digest(RESULT))
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(cli.parse_args().write)
