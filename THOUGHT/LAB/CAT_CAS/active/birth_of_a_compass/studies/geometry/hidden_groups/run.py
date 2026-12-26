"""Score blind links and decisions against each hidden partition and its paired controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from laboratory import ALL, METHODS, one, require
from observer import compatible, select


HERE = Path(__file__).resolve().parent
RESULT, RECORDS = HERE / "results.json", HERE / "records.jsonl"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {s: digest(HERE / s) for s in ("PROTOCOL.md", "observer.py", "laboratory.py", "run.py",
            "../self_calibration/calibration.py", "../self_calibration/groups.py",
            "../when_to_stop/exact_paths.py", "../when_to_stop/stopping.py",
            "../when_to_stop/trials.py", "../active_inquiry/experiment.py",
            "../active_inquiry/inquiry.py", "../prediction_control/apparatus.py",
            "../prediction_control/forecast.py", "../prediction_control/evaluate.py",
            "../prediction_control/control.py", "../independent_instruments/switches.py",
            "../independent_instruments/worlds.py", "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def static():
    # For every possible noiseless reading relative to forecast A, test
    # whether A and B can each explain it with some partition and polarity.
    roles = (0, 0, 0, 0, 1, 1)
    delta = sum(b << i for i, b in enumerate(roles))
    outputs = {0: set(), 1: set()}
    mixed = 0
    for groups in ALL:
        mixed += int(select(groups, roles) is not None)
        for mask in range(1 << (max(groups)+1)):
            bits = sum(((mask >> g) & 1) << i for i, g in enumerate(groups))
            outputs[0].add(bits)
            outputs[1].add(bits ^ delta)
    return dict(partitions=len(ALL), mixed=mixed, pure=len(ALL)-mixed,
                possible=[len(v) for v in outputs.values()],
                ambiguous=len(outputs[0] & outputs[1]))


def summarize(rows, method):
    n = len(rows)
    correct = transfer = answered = links = good = 0
    cost = loss = exact = member = classification = total_size = 0
    reasons = Counter()
    for row in rows:
        answer, spent, reason, estimate, link, size = row["outcomes"][method]
        reasons[reason] += 1
        cost += spent
        total_size += size
        if estimate is not None:
            exact += int(estimate == row["groups"])
            member += int(row["groups"] in compatible(estimate) if method != "oracle"
                          else row["groups"] == estimate)
            classification += int((link is not None) == row["solvable"])
        if link is not None:
            i, j = link
            links += 1
            good += int(row["groups"][i] == row["groups"][j] and row["roles"][i] != row["roles"][j])
        if answer is not None:
            hit, match, error = row["scores"][answer]
            answered += 1
            correct += hit
            transfer += match
            loss += error
    return dict(n=n, exact=exact, true_in_family=member, mean_family=total_size/n,
                classification=classification, linked=links, true_links=good,
                correct=correct, wrong=answered-correct, withheld=n-answered,
                conditional_error=(answered-correct)/answered if answered else None,
                transfer=transfer, mean_cost=cost/n, reasons=dict(reasons),
                loss=round((loss+n-answered)/n, 10),
                conditional_loss=round(loss/answered, 10) if answered else None)


def replay(write=False):
    initial = sources()
    rows, logs = [], []
    for i in range(4*len(ALL)):
        row, log = one(i)
        rows.append(row)
        logs.append(log)
    groups = dict(all=rows, mixed=[r for r in rows if r["solvable"]],
                  pure=[r for r in rows if not r["solvable"]])
    summary = {key: {m: summarize(rs, m) for m in METHODS} for key, rs in groups.items()}
    for method in METHODS:
        a, b, c = [summary[k][method] for k in ("all", "mixed", "pure")]
        print(method, "exact / possible", a["exact"], a["classification"],
              "mixed right / wrong / withheld", b["correct"], b["wrong"], b["withheld"],
              "pure", c["correct"], c["wrong"], c["withheld"], flush=True)
    records = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n"
                      for r in rows).encode("ascii")
    data = dict(sha256=initial, static=static(), summary=summary, records_sha256=sha256(records).hexdigest(),
                classified=sum(r.get("learned") == r["roles"] for r in rows),
                sensor_rows=sum(a["phase_rows"] for a, _ in logs),
                old_phase_trials=sum(a["original"]["phase_trials"] for a, _ in logs),
                pulse_cells=sum(b["cells"] for _, b in logs), sample=logs[0],
                cache_sha256=sha256(encode(logs)).hexdigest())
    require(initial == sources(), "Inputs changed during run")
    for p, raw in ((RESULT, encode(data)), (RECORDS, records)):
        if write:
            p.write_bytes(raw)
        require(raw == p.read_bytes(), f"Changed replay at {p.name}")
    print("Roles", data["classified"], "static", data["static"], "replay", digest(RESULT))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Save evidence from the registered run")
    flags.add_argument("--check", action="store_true", help="Require exact replay (default)")
    replay(parser.parse_args().write)
