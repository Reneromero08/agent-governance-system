"""Reproduce the finite geometry and blind evaluation. Only --write updates results.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from hashlib import sha256
import json
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

from atlas import HERE, enumerate_all, require
from experience import fit
from geometry import study
from scoring import evaluate

RESULT = HERE / "results.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    names = ("PROTOCOL.md", "atlas.py", "experience.py", "geometry.py", "learner.py",
             "scoring.py", "run.py", "Knowability.lean", "../discovery_law/panels.py",
             "../discovery_law/independent.py", "../discovery_law/observer.py",
             "../../birth_of_a_distinction/world.py", "../../../../_lib/formula.py")
    return {name: digest(HERE / name) for name in names}


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def replay(write=False):
    hashes = sources()
    test, predictions, validation, training = fit()
    print("Predictions frozen.", training["predicted_histograms_sha256"], flush=True)
    atlas = enumerate_all()
    require(len(validation) == 192 and not set(validation).intersection(test) and
            all(atlas[r].hist == h for r, h in validation.items()), "Training feed mismatch")
    for s in training["sessions"].values():
        require(s["tape"]["disturbed"] == 384*16*16, "Calibration budget changed")
    geometry = study(atlas)
    scores = evaluate(test, predictions, atlas)
    data = dict(sha256=hashes, geometry=geometry, training=training, held_out=scores)
    print("Profiles", scores["profile_matches"], flush=True)
    for key in ("overall", "reversals"):
        stats = scores[key]
        print(key, stats["menus"], {k: v["coverage_pct"] for k, v in
                                     stats.get("policies", {}).items()}, flush=True)
    require(sources() == hashes, "Inputs changed during run")
    blob = encode(data)
    if write:
        RESULT.write_bytes(blob)
    require(blob == RESULT.read_bytes(), "Report differs from replay")
    print("Reproduced", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
