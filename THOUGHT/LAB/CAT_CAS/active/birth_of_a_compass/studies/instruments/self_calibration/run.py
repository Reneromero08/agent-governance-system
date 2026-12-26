"""Replay reference calibration and evaluate all rules against paired feedback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from calibration import LIMIT, ROLES, ROUTES, Outcome, decide
from orientation import census
from panels import one, require


HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"
RECORDS = HERE / "records.jsonl"
SEEDS = tuple(1510000+100*i for i in range(512))
CHANNELS = {str(i): tuple((i >> j) & 1 for j in range(3)) for i in range(8)}
CHANNELS.update(shuffle=(2, 2, 2), shuffle_q=(0, 0, 2))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {s: digest(HERE / s) for s in ("PROTOCOL.md", "calibration.py", "orientation.py",
            "panels.py", "run.py", "../when_to_stop/stopping.py", "../when_to_stop/trials.py",
            "../active_inquiry/experiment.py", "../active_inquiry/inquiry.py",
            "../prediction_control/apparatus.py", "../prediction_control/forecast.py",
            "../prediction_control/evaluate.py", "../prediction_control/control.py",
            "../independent_instruments/switches.py", "../independent_instruments/worlds.py",
            "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def votes(record):
    # Earliest observation is the low bit.
    bits = int(record, 16)
    for _ in range(LIMIT):
        yield bits & 1
        bits >>= 1


def evaluate(row, channel, method):
    if not row["streams"]:
        return Outcome(None, (None,)*3, (0,)*3, "setup")
    streams = {r: votes(row["streams"][r][k]) for r, k in zip(ROLES, channel, strict=True)}
    return decide(method, streams)


def summarize(rows, outcomes, channel):
    n = len(rows)
    scores = [row["scores"][o.answer] for row, o in zip(rows, outcomes, strict=True)
              if o.answer is not None]
    m = len(scores)
    right = sum(s[0] for s in scores)
    loss = sum(s[2] for s in scores)
    costs = sorted(sum(o.cost) for o in outcomes)
    require(max(costs) <= LIMIT, "Joint budget exceeded")
    observed = {}
    for i, role in enumerate(ROLES[:2]):
        answers = [o.estimates[i] for o in outcomes if o.estimates[i] is not None]
        observed[role] = dict(estimated=len(answers),
                              wrong=sum(v != channel[i] for v in answers) if channel[i] < 2 else None)
    both = [o for o in outcomes if None not in o.estimates[:2]]
    joint = sum(o.estimates[:2] == channel[:2] for o in both) if 2 not in channel[:2] else None
    return dict(correct=right, wrong=m-right, withheld=n-m, coverage=m/n,
                error_per_answer=(m-right)/m if m else None, transfer=sum(s[1] for s in scores),
                conditional_loss=round(loss/m, 10) if m else None, loss=round((loss+n-m)/n, 10),
                reasons=dict(Counter(o.reason for o in outcomes)), observations=sum(costs),
                mean=sum(costs)/n, p90=costs[(9*n-1)//10],
                mean_by_role={r: sum(o.cost[i] for o in outcomes)/n for i, r in enumerate(ROLES)},
                references=observed, both_measured=len(both), both_correct=joint,
                decisions_sha256=sha256(encode(outcomes)).hexdigest())


def replay(write=False):
    initial = sources()
    rows, receipts = [], []
    for seed in SEEDS:
        row, receipt = one(seed)
        rows.append(row)
        receipts.append(receipt)
    results = {}
    for name, channel in CHANNELS.items():
        group = {}
        for method in ROUTES:
            outcomes = [evaluate(row, channel, method) for row in rows]
            group[method] = summarize(rows, outcomes, channel)
        results[name] = group
        print(name, " ".join(f"{key}={s['correct']}/{s['wrong']}/{s['withheld']}"
                             for key, s in group.items()), flush=True)
    journal = "".join(json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False)+"\n"
                      for r in rows).encode("ascii")
    data = dict(sha256=initial, n=len(rows), aligned=sum(r.get("aligned", False) for r in rows),
                coupled=sum(3*LIMIT for r in rows if "twin_digest" in r),
                channels=CHANNELS, summary=results, orientation=census(),
                records_sha256=sha256(journal).hexdigest(), cache_sample=receipts[0],
                cache_sha256=sha256(encode(receipts)).hexdigest(),
                sensor_rows=sum(d["phase_rows"] for d in receipts),
                old_phase_trials=sum(d["original"]["phase_trials"] for d in receipts))
    require(initial == sources(), "Inputs changed during run")
    for path, raw in ((RESULT, encode(data)), (RECORDS, journal)):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay mismatch at {path.name}")
    print("Aligned", data["aligned"], "coupled vectors", data["coupled"], "replay", digest(RESULT))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Record results and vote panels")
    flags.add_argument("--check", action="store_true", help="Require exact replay (default)")
    replay(parser.parse_args().write)
