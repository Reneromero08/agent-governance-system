"""Replay the registered independent fits and control interventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import switches
import waves
from evaluate_cuts import compare, cut, degree, population, score
from worlds import (RATES, TIED, coordinates, exchange, loans, observe, physical,
                    require, sample, spectra)

HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"
ARMS = ("linear", "quadratic", "cubic", "swap", "shuffle", "tied", "sealed")
SIZES = (64, 512, 4096)
A = ("parity", "products")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {n: digest(HERE / n) for n in ("PROTOCOL.md", "switches.py", "waves.py",
            "worlds.py", "evaluate_cuts.py", "run.py", "../blind_geometry/world.py")}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def fit(x, y):
    # Raw independent views only. Neither observer gets an evaluation callback.
    return dict(parity=switches.fit(x, False), products=switches.fit(x, True),
                real=waves.fit(y))


def one(seed, sensors, settings, arm):
    a, b, tokens, _ = sensors
    order = {"quadratic": 2, "cubic": 3}.get(arm, 1)
    z = coordinates(seed, order)
    rates = TIED if arm == "tied" else RATES
    left = sample(seed+3, z, rates)
    right = sample(seed+4, z, rates)
    control_hash = None
    if arm == "swap":
        rename = exchange(z)
        matched = rename[right]
        control_hash = spectra(right, matched, rename)
        right = matched
    elif arm == "shuffle":
        after = right[:, 1].copy()
        right[:, 1] = np.random.default_rng(seed+7).permutation(after)
        require(np.array_equal(np.sort(after), np.sort(right[:, 1])), "Endpoint drift")
    elif arm == "sealed":
        fold = np.minimum(np.arange(16), 15-np.arange(16))
        a, b = a[fold], b[fold]
    x = observe(a, left, settings[0])
    y = observe(b, right, settings[1])
    sizes = SIZES if arm in ARMS[:3] else SIZES[-1:]
    frozen = {n: fit(x[:n], y[:n]) for n in sizes}
    # Unblind only here. Unseen settings and the original tokens stay in scoring.
    target = cut(z & 1)
    other = cut((z >> 1) & 1) if arm == "swap" else target
    require(degree(target) == order, "Hidden mode degree mismatch")
    outcomes = {}
    for n, models in frozen.items():
        row = {name: score(models[name], a, tokens, target) for name in A}
        row["real"] = score(models["real"], b, tokens, other)
        row["pairs"] = {name: compare(row[name], row["real"]) for name in A}
        row["basis"] = [len(models["products"].checks), models["real"].dimension]
        outcomes[str(n)] = row
    return dict(seed=seed, target=target, other=other, outcomes=outcomes,
                spectrum=control_hash, training_sha256=sha256(left.tobytes()+right.tobytes()).hexdigest())


def summarize(rows, n):
    data = [r["outcomes"][str(n)] for r in rows]
    scores = {}
    for method in (*A, "real"):
        scores[method] = {key: sum(v[method][key] for v in data)
                          for key in ("stable", "valid", "hit")}
        scores[method]["ties"] = sum(v[method]["ties"] > 1 for v in data)
    for method in A:
        scores[method].update({key: sum(v["pairs"][method][key] for v in data)
                               for key in ("both", "agree")})
    return scores


def summarize_arm(rows):
    keys = [str(n) for n in SIZES if str(n) in rows[0]["outcomes"]]
    totals = {k: summarize(rows, k) for k in keys}
    records = []
    for r in rows:
        s = r["outcomes"]["4096"]
        records.append([r["seed"], r["target"], r["other"],
                        *[s[name]["key"] if s[name]["valid"] else None for name in (*A, "real")]])
    return dict(n=len(rows), summary=totals, results=records, sample=rows[0],
                sha256=sha256(encode(rows)).hexdigest())


def replay(write=False):
    initial = sources()
    rows = {name: [] for name in ARMS}
    logs, exact = [], {}
    for i in range(32):
        seed = 910000 + 100*i
        sensors = physical(seed)
        settings = (loans(seed+5), loans(seed+6))
        require(all(len(np.unique(m)) == 5 for m in settings), "Unexpected loan support")
        for arm in ARMS:
            rows[arm].append(one(seed, sensors, settings, arm))
            if arm in ("linear", "quadratic", "cubic", "tied"):
                z = coordinates(seed, {"quadratic": 2, "cubic": 3}.get(arm, 1))
                info = population(z, TIED if arm == "tied" else RATES)
                require(info == exact.setdefault(arm, info), "Population changed with basis")
        logs.append(sensors[-1])
    arms = {name: summarize_arm(r) for name, r in rows.items()}
    for name, arm in arms.items():
        scores = arm["summary"]["4096"]
        print(name, "valid", [m["valid"] for m in scores.values()],
              "matched", [scores[m]["agree"] for m in A],
              "target", [m["hit"] for m in scores.values()], flush=True)
    data = dict(sha256=initial, arms=arms, population=exact, population_denominator=16*100**4,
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
    flags.add_argument("--write", action="store_true", help="Replace the report")
    flags.add_argument("--check", action="store_true", help="Require an exact replay (default)")
    replay(parser.parse_args().write)
