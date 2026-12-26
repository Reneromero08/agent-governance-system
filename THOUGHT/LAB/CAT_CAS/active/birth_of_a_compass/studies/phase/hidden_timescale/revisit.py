"""Post hoc fixed-time diagnostics for early decisions and the edge of the lag menu.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revisit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from math import prod
import json

from observer_time import (CUTOFF, RATIO, DELAYS, POW3, SUBSETS, checkpoint, residuals,
                           short_lane, weights)
from timescale import BALANCED, CONTROLS, HERE, RECORDS, RESULT, digest, encode, require
from time_world import unpack

EXTRA = HERE / "revisit.json"


def wide(trace):
    """One fixed 512-reading decision with 256 lags and doubled cutoffs."""
    if len(trace) != 512:
        raise ValueError("Widening needs exactly 512 observations")
    keep = []
    for k, z in enumerate(residuals(trace)):
        for d in range(1, 257):
            m = 512-d
            changes = ((z >> d) ^ (z % (1 << m))).bit_count()
            if POW3[m-changes] >= (2*CUTOFF << m):
                keep.append((k, z))
                break
    if len(keep) != 1:
        return None
    k, z = keep[0]
    bits = bytes((z >> t) & 1 for t in range(512))
    likelihood = list(weights(z, 512))
    for d in range(129, 257):
        likelihood.append(prod(short_lane(bits[r::d]) for r in range(d)))
    best = max(likelihood)
    remaining = [j for j, p in enumerate(likelihood, 1) if 2*RATIO*p > best]
    return (k, remaining[0]) if len(remaining) == 1 else None


def task_family(observed, trusted):
    """With arbitrary redirection even a perfect record can describe a different bank."""
    if not trusted or observed is None:
        return tuple((k, j) for k in SUBSETS for j in DELAYS)
    return (observed,)


def status(pair, actual):
    if pair is None or pair[1] is None:
        return "held"
    return "right" if tuple(pair) == actual else "wrong"


def analyze(write=False):
    data = json.loads(RESULT.read_bytes())
    require(data["records_sha256"] == digest(RECORDS), "Changed records")
    transitions, errors = Counter(), []
    widened = {k: Counter(right=0, wrong=0, held=0) for k in ("flat", "outside")}
    ambiguous = 0
    for row in map(json.loads, RECORDS.read_bytes().splitlines()):
        if row["index"] >= BALANCED:
            continue
        require(row["valid"], "Snapshot comparisons need the full panel")
        actual = (row["k"], row["d"])
        frozen = row["decisions"]["256"]["joint"]
        trace = unpack(row["trace"][:256])
        revised = checkpoint(trace, ("joint",))["joint"]
        old, new = status(frozen[:2], actual), status(revised[:2], actual)
        transitions[old+"_to_"+new] += 1
        if "wrong" in (old, new):
            errors.append(dict(index=row["index"], truth=actual, frozen=frozen, snapshot=revised))
        if row["index"] >= CONTROLS:
            continue
        controls = row["controls"]
        for name, counts in widened.items():
            result = wide(unpack(controls[name]))
            counts[status(result, (row["k"], 129) if name == "outside" else None)] += 1
        # The simulator checks equality of the two worlds in time_world.Tape.read.
        decision = checkpoint(unpack(controls["proxy"]), ("joint",))["joint"]
        pair = decision[:2] if decision.delay is not None else None
        possible = task_family(pair, trusted=False)
        require((0, 7) in possible and (5, 7) in possible, "Unwarranted task claim")
        ambiguous += 1
    require(sum(transitions.values()) == BALANCED and ambiguous == CONTROLS, "Missing cases")
    out = dict(transition_256=transitions, errors=errors, expanded_512=widened,
               ambiguous=ambiguous, primary_sha256=digest(RESULT),
               diagnostic_sha256=digest(HERE / "revisit.py"))
    if write:
        EXTRA.write_bytes(encode(out))
    require(EXTRA.read_bytes() == encode(out), "Diagnostic replay differs")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(analyze(parser.parse_args().write))
