"""Exploratory checks after the frozen run. Reproduce the four-probe exception.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B followup.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect coherent false equations with controlled observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a detection decision for calibration
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path

import probe
import stress

HERE = Path(__file__).resolve().parent


def panel(records):
    returns = []
    for r in records:
        n, s = len(r["fresh"]), len(r["separates"])
        # Worst-case misses without replacement under the directed rule.
        returns.append(n-s)
    return dict(pairs=len(records), prime_53_splits=sum(53 in r["separates"] for r in records),
                prime_53_occupied=sum(53 in r["occupied"] for r in records),
                min_available=min(len(r["fresh"]) for r in records),
                max_blind=max(returns))


def exception():
    # Selected by searching powers of 2 and 3 for a long initial run of
    # unoccupied blind primes. Integers are rebuilt and checked from scratch.
    B, C = 3**7632, 2**12096
    x, y = stress.twins(B, C)
    stress.check_that(1 < C < B < 2*C and x[1]%9 == x[2]%4 == 0, "Invalid cap-two twin")
    z = stress.enumerate_probes((x, y))
    failed = []
    for group in combinations(z["fresh"], 4):
        if all((x[1]+probe.directed(y, p)*x[0]) % p == 0 for p in group):
            failed.append(group)
    n = len(z["fresh"])
    stress.check_that(len(failed) == comb(n-len(z["separates"]), 4) and
                      tuple(z["fresh"][:4]) in failed, "Unexpected miss set")
    return dict(B_exponent_three=7632, C_exponent_two=12096, failed_four_sets=failed,
                prob_miss_four=str(Fraction(len(failed), comb(n, 4))),
                total_four_sets=comb(n, 4), **z)


def calibration(data):
    # A one-step actuator error on an otherwise honest world is itself a
    # source of disagreement. Vary the actuator only, with no substitutions.
    rows = json.loads(data)["primes"]["twins"]
    total = correct_alarms = slipped_alarms = 0
    for pair in rows:
        if pair["cap"] != 2:
            continue
        for row in pair["rows"]:
            a, b, c = row
            for p in probe.PANEL:
                if a*b*c % p == 0:
                    continue
                m = probe.directed(row, p)
                total += 1
                correct_alarms += (b+m*a) % p != 0
                slipped_alarms += (b+((m+1)%p)*a) % p != 0
    return dict(clean_probes=total, false_alarms=correct_alarms,
                false_alarms_if_one_step_slip=slipped_alarms)


def run():
    frozen = (HERE/"results.json").read_bytes()
    original = (HERE.parent/"selective_resolution"/"faults.json").read_bytes()
    geometry = json.loads(frozen)["geometry"]
    return dict(known=panel(geometry["known"]), new=panel(geometry["new"]),
                counterexample=exception(), calibration=calibration(original),
                sources={"results.json": sha256(frozen).hexdigest(),
                         "followup.py": sha256(Path(__file__).read_bytes()).hexdigest(),
                         "../selective_resolution/faults.json": sha256(original).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = (json.dumps(run(), sort_keys=True, indent=2)+"\n").encode("ascii")
    path = HERE/"followup.json"
    if args.write:
        path.write_bytes(content)
    stress.check_that(path.read_bytes() == content, "Follow-up differs")
    print(content.decode())
