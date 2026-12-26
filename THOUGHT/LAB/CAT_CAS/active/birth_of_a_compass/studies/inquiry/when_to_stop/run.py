"""Reproduce sequential decisions, matched fixed tests and exact stopping distributions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from exact_paths import census
from trials import CHANNELS, POLICIES, outcomes, require, simulate


HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"
RECORDS = HERE / "records.jsonl"
SEEDS = tuple(1410000+100*i for i in range(512))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {s: digest(HERE / s) for s in ("PROTOCOL.md", "stopping.py", "exact_paths.py",
            "trials.py", "run.py", "../active_inquiry/experiment.py",
            "../active_inquiry/inquiry.py", "../prediction_control/apparatus.py",
            "../prediction_control/forecast.py", "../prediction_control/evaluate.py",
            "../prediction_control/control.py", "../independent_instruments/switches.py",
            "../independent_instruments/worlds.py", "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def summarize(pairs):
    n = len(pairs)
    answers = [score for d, score in pairs if d.answer is not None]
    m = len(answers)
    correct = sum(s[0] for s in answers)
    transfer = sum(s[1] for s in answers)
    total_loss = sum(s[2] for s in answers)
    cost = sorted(d.spent for d, _ in pairs)
    reasons = Counter(d.reason for d, _ in pairs)
    return dict(answered=m, correct=correct, wrong=m-correct, transfer=transfer,
                early=reasons["weak"], cap=reasons["cap"], setup=reasons["setup"],
                fixed_abstain=reasons["budget"], coverage=m/n, error=(m-correct)/n,
                conditional_error=(m-correct)/m if m else None,
                mean=sum(cost)/n, p50=cost[(n-1)//2], p90=cost[(9*n-1)//10],
                conditional_loss=round(total_loss/m, 10) if m else None,
                loss=round((total_loss + n-m)/n, 10))


def replay(write=False):
    initial = sources()
    exact = census()
    rows, receipts = [], []
    for seed in SEEDS:
        row, receipt = simulate(seed)
        rows.append(row)
        receipts.append(receipt)
    summary = {}
    for channel in CHANNELS:
        scores = [outcomes(r, channel) for r in rows]
        summary[channel] = {k: summarize([s[k] for s in scores]) for k in POLICIES}
        s = summary[channel]["sequential"]
        print(channel, "right / wrong / weak / cap / mean", s["correct"], s["wrong"],
              s["early"], s["cap"], s["mean"], flush=True)
    records = "".join(json.dumps(row, separators=(",", ":"), sort_keys=True,
                                allow_nan=False)+"\n" for row in rows).encode("ascii")
    data = dict(sha256=initial, n=len(rows), aligned=sum(r["aligned"] for r in rows),
                useful=sum(r["choice"] == r["useful"] for r in rows),
                exact=exact, summary=summary, records_sha256=sha256(records).hexdigest(),
                sensor_rows=sum(d["phase_rows"] for d in receipts),
                old_phase_trials=sum(d["original"]["phase_trials"] for d in receipts),
                cache_sample=receipts[0], cache_sha256=sha256(encode(receipts)).hexdigest())
    require(initial == sources(), "Inputs changed during execution")
    for path, raw in ((RESULT, encode(data)), (RECORDS, records)):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Changed replay at {path.name}")
    print("aligned", data["aligned"], "worst shuffle", exact["worst_answer"], digest(RESULT))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Write results and vote records")
    flags.add_argument("--check", action="store_true", help="Require exact replay (default)")
    replay(parser.parse_args().write)
