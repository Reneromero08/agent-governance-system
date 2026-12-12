"""Evaluate paid calibrations on the frozen coherent stream.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import prod
from os.path import relpath
from pathlib import Path
from random import Random
import sys

import calibrate as cal
import instrument as ins

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"coherent_substitution"
BUDGETED = HERE.parent/"budgeted_trust"
sys.path.insert(1, str(PREVIOUS))
sys.path.insert(1, str(BUDGETED))
import probe
import trust
import world
from run import require


def reference_pools():
    """Classify using only the capped support of ordinary calibration sums."""
    pools = {}
    for p in probe.PANEL:
        if p < 5:  # A primitive sum occupies 2. Fresh 3 has no nontrivial cycle.
            continue
        pools[p] = tuple([row for row in world.ORDINARY if world.FACTORS[row[i]][0] % p == 0]
                         for i in (1, 2))
        require(all(pools[p]), "Unavailable standards")
    return pools


def stream(tape):
    pools = reference_pools()
    for seed in world.SEEDS:
        choose = Random(seed+310041)
        rng = Random(seed+772053)
        for block in world.stream("coherent", seed, tape):
            contexts = {p: (tuple(rng.choice(pool) for pool in pair), ins.settings(p, rng))
                        for p, pair in pools.items()}
            for case in block:
                view = case.public
                y = trust.screen(view)
                require(y and len(view.initial) == 1 and (case.truth != y) == case.fault,
                        "Bad coherent case")
                fresh = [p for p in probe.PANEL if prod(y) % p]
                choose.shuffle(fresh)
                require(len(fresh) >= 3 and min(fresh) >= 5, "Panel changed")
                jobs = []
                for p in fresh[:3]:
                    refs, banks = contexts[p]
                    jobs.append((p, probe.directed(y, p), refs, banks[view.bank]))
                yield case.truth, y, case.fault, jobs


def classify(alarms):
    if any(alarms):
        return "flag"
    return "abstain" if None in alarms else "accept"


def evaluate():
    stats = {(s, name): Counter() for s in ins.CONDITIONS for name in cal.NAMES}
    tape = world.tape_state()
    digest = sha256()
    n = faults = 0
    for x, y, bad, jobs in stream(tape):
        n += 1
        faults += bad
        for s in ins.CONDITIONS:
            plants = [(ins.setup(s, p, refs, x, y, laws[s]), t) for p, t, refs, laws in jobs]
            for name in cal.NAMES:
                row = stats[s, name]
                alarms = []
                for plant, t in plants:
                    result, pulses, bits = ins.purchase(name, plant, t)
                    trusted, cmd, alarm = result
                    identity = plant.physical == ins.affine(plant.p)
                    sent = cmd is not None
                    delivered = sent and plant.physical[cmd] == t
                    row["identity"] += identity
                    row["false_trust"] += trusted and not identity
                    row["false_distrust"] += not trusted and identity
                    row["delivered"] += delivered
                    row["misdelivered"] += sent and not delivered
                    row["no_command"] += not sent
                    row["unresolved"] += alarm is None
                    row["pulses"] += pulses
                    row["bits"] += bits
                    row["max_pulses"] = max(row["max_pulses"], pulses)
                    alarms.append(alarm)
                    digest.update(bytes((plant.p, t, trusted, cmd if sent else 255,
                                         2 if alarm is None else alarm, pulses, bits)))
                row[("bad_" if bad else "clean_") + classify(alarms)] += 1

    require((n, faults) == (32000, 3200), "Wrong cohort")
    rows = {}
    for (s, name), row in stats.items():
        row["extra_credits"] = 4*row["pulses"]
        require(row["delivered"]+row["misdelivered"]+row["no_command"] == 3*n and
                sum(row["bad_"+key] for key in ("flag", "accept", "abstain")) == faults and
                sum(row["clean_"+key] for key in ("flag", "accept", "abstain")) == n-faults,
                "Accounting error")
        for prefix in ("clean_", "bad_"):
            for outcome in ("flag", "accept", "abstain"):
                row.setdefault(prefix+outcome, 0)
        rows.setdefault(s, {})[name] = dict(row)

    def restored(s, name):
        r = stats[s, name]
        return (r["false_trust"] == r["false_distrust"] == 0 and
                r["delivered"] == 3*n and r["unresolved"] == 0 and
                r["bad_flag"] == faults and r["clean_accept"] == n-faults)

    checks = dict(primary=restored("target_slip", "Local"),
                  stable=all(restored(s, k) for k in ("Local", "Reference")
                             for s in ("identity", "shift", "double", "mixed")),
                  stuck=all(stats["stuck", k]["no_command"] == 3*n
                            for k in ("Local", "Reference")))
    return dict(n=n, faults=faults, jobs=3*n, initial_credits=n, rows=rows,
                checks=checks, decisions_sha256=digest.hexdigest(), tape=world.receipt(tape),
                original=original(), exhaustive=exhaustive(), sources=pinned())


def known_standards(p):
    return (1, p, p+1), (1, p-1, p)


def original():
    previous = json.loads((PREVIOUS/"followup.json").read_bytes())["calibration"]
    counts = Counter()
    for pair in world.TWINS:
        for x in pair["rows"]:
            for p in probe.PANEL:
                if prod(x) % p == 0:
                    continue
                counts["n"] += 1
                t = probe.directed(x, p)
                for s in ("identity", "shift", "target_slip"):
                    plant = ins.setup(s, p, known_standards(p), x, x,
                                      ins.affine(p, 1, int(s != "identity")))
                    for name in ("Raw", "Reference", "Local"):
                        result, _, _ = ins.purchase(name, plant, t)
                        require(result.alarm is not None, "Missing clean result")
                        counts[s+"_"+name] += result.alarm
    require((counts["n"], counts["identity_Raw"], counts["shift_Raw"]) ==
            (previous["clean_probes"], previous["false_alarms"],
             previous["false_alarms_if_one_step_slip"]), "Previous result drift")
    return dict(false_alarms=dict(counts))


def exhaustive():
    """Every hidden residue, requested residue and affine map, including zero gain."""
    stats = Counter()
    for p in (2, 3, 5, 7, 11, 13):
        for g, d, r, t in product(range(p), repeat=4):
            x = 1, p-r, p-r+1
            plant = ins.setup("mixed", p, known_standards(p), x, x, ins.affine(p, g, d))
            stats["invertible" if g else "stuck"] += 1
            for name in ("Reference", "Local"):
                out, _, _ = ins.purchase(name, plant, t)
                require(out.trusted == ((g, d) == (1, 0)), "Incorrect trust")
                if g:
                    require(out.command is not None and (g*out.command+d) % p == t
                            and out.alarm == (r != t), "Failed inversion or alarm")
                else:
                    require(out.command is None and out.alarm is None, "Stuck use")
    return dict(primes=[2, 3, 5, 7, 11, 13], checked_per_policy=dict(stats))


def pinned():
    paths = [HERE/"PROTOCOL.md", HERE/"experiment.py", HERE/"instrument.py", HERE/"calibrate.py",
             PREVIOUS/"probe.py", PREVIOUS/"followup.json", BUDGETED/"world.py",
             BUDGETED/"trust.py", world.PREVIOUS/"run.py", world.PREVIOUS/"policy.py",
             world.PREVIOUS/"faults.json", HERE.parent/"automorphic_instruments"/"apparatus.py",
             HERE.parent/"automorphic_instruments"/"inputs.py"]
    return {relpath(p, HERE): sha256(p.read_bytes()).hexdigest() for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    data = (json.dumps(result, indent=2, sort_keys=True)+"\n").encode("ascii")
    path = HERE/"results.json"
    if args.write:
        path.write_bytes(data)
    require(data == path.read_bytes(), "Run drift")
    print(result["checks"], result["original"], result["exhaustive"])
    for s in ins.CONDITIONS:
        r = result["rows"][s]["Local"]
        print(s, r["delivered"], r.get("bad_flag", 0), r.get("clean_flag", 0), r["pulses"])
