"""Replay independently trained prediction and control on the registered starting splits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from apparatus import build, require
from evaluate import one
from population import HORIZONS, census


HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"
ARMS = {**{f"h{h}": dict(h=h) for h in HORIZONS},
        "disabled": dict(h=4, actuator=14), "shuffled": dict(h=4, shuffle=True),
        "even": dict(h=4, design="even"), "anchor": dict(h=4, design="anchor")}
SCORES = ("p_native", "p_self", "p_cross", "p_cost", "p_gain",
          "c_native", "c_self", "c_cross", "c_cost", "c_gain", "c_best")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {n: digest(HERE / n) for n in ("PROTOCOL.md", "apparatus.py", "forecast.py",
            "control.py", "population.py", "evaluate.py", "run.py",
            "../independent_instruments/worlds.py", "../independent_instruments/switches.py",
            "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def summarize(rows):
    counts = {k: sum(r[k] for r in rows) for k in
              ("slow", "optimal", "train_agree", "agree", "test_errors", "reversed_on_test")}
    counts["ties"] = sum(r["p_ties"] > 1 for r in rows)
    counts["test_starts"] = sum(len(r["test"]) for r in rows)
    counts["p_harm"] = sum(r["p_gain"] < 0 for r in rows)
    counts["c_harm"] = sum(r["c_gain"] < 0 for r in rows)
    scores = {k: round(float(np.mean([r[k] for r in rows])), 10) for k in SCORES}
    return dict(n=len(rows), **counts, **scores)


def replay(write=False):
    initial = sources()
    exact = census()
    rows = {name: [] for name in ARMS}
    logs = []
    for i in range(32):
        world = build(1210000+100*i)
        logs.append(world.receipt)
        for name, settings in ARMS.items():
            rows[name].append(one(world, **settings))
    summary = {arm: summarize(values) for arm, values in rows.items()}
    for name, s in summary.items():
        print(name, "train / all", s["train_agree"], s["agree"], "MSE", s["p_self"],
              s["p_cross"], "reward", s["c_self"], s["c_cross"], flush=True)
    # Descriptive breakdown, selected after seeing the registered even-start run.
    reversed_ids = [i for i, r in enumerate(rows["even"]) if r["reversed_on_test"]]
    breakdown = {arm: summarize([rows[arm][i] for i in reversed_ids])
                 for arm in ("even", "anchor") if reversed_ids}
    data = dict(sha256=initial, summary=summary, population=exact, rows=rows,
                posthoc_reversed=breakdown,
                sensor_rows=sum(d["phase_rows"] for d in logs),
                old_phase_trials=sum(d["original"]["phase_trials"] for d in logs),
                cache_sample=logs[0], cache_sha256=sha256(encode(logs)).hexdigest())
    require(initial == sources(), "Inputs changed during run")
    raw = encode(data)
    if write:
        RESULT.write_bytes(raw)
    require(RESULT.read_bytes() == raw, "Result differs from replay")
    print("Exact replay", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Save the deterministic report")
    flags.add_argument("--check", action="store_true", help="Require an exact replay (default)")
    replay(parser.parse_args().write)
