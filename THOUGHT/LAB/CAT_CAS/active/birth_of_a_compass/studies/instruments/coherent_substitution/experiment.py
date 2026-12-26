"""Replay the frozen coherent stream with the two causal paths crossed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect coherent false equations with controlled observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a detection decision for calibration
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from random import Random
import sys

import probe

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"budgeted_trust"
sys.path.insert(1, str(PREVIOUS))
import trust
import world
from run import require
import stress

LIMITS = (0, 1, 2, 4, 8, 16)
# First switch is actuator access. Second is static reference access.
MODES = {"closed": (False, False), "actuator": (True, False),
         "reference": (False, True), "both": (True, True)}
FIELDS = ("faults", "detected", "wrong", "false_alarm", "accepted", "correct",
          "questions", "actions", "extra_credits")
SEED_OFFSET = 310041


def read(query, acted, static):
    if query[0] == "shear":
        _, p, m = query
        require(p in probe.PANEL and 0 <= m < p, "Invalid shear")
        a, b, c = acted
        # The actuator takes the preparation, not a policy-supplied integer.
        # The only returned value is one bit of its clipped support.
        shifted = a, b+m*a, c+m*a
        require(trust.valid(shifted), "Invalid preparation")
        return shifted[1] % p == 0
    kind, p, i, h = query
    require(kind == "level" and h > 2 and 0 <= i < 3, "Bad threshold")
    return static[i] % (p**h) == 0


def replay(plan, acted, static, reported, closed):
    """Run until the first contradiction. Reprice and replay each prefix."""
    paid = {}

    def request(q):
        require(q not in paid, "Repeated purchase")
        bit = read(q, acted, static)
        if closed:
            require(bit == read(q, reported, reported), "Paired worlds differ")
        paid[q] = bit
        return bit

    stop, cost = probe.inspect(plan, max(LIMITS), request)
    require(cost == len(paid), "Instrument accounting")
    if closed:
        require(not stop, "Spurious distinction")
    for limit in LIMITS:
        n = min(cost, limit)
        allowed = {q: paid[q] for q, _ in plan[:n]}
        verdict = stop and cost <= limit
        require(probe.inspect(plan, limit, allowed.pop) == (verdict, n)
                and not allowed, "Access outside paid transcript")
        yield limit, verdict, n


def exposure(cases, rng):
    for case in cases:
        view = case.public
        y = trust.screen(view)
        require(y and trust.valid(y) and len(view.initial) == 1, "Unexpected start")
        require((y != case.truth) == case.fault, "Incorrect fault assignment")
        # Neither the hidden truth nor the alternative is supplied to the planner.
        plans = probe.plans(y, view.initial, view.cap, rng)
        require(trust.complete(view, case.rest) == ((y,), False), "Not a coherent record")
        require([q[1] for q, _ in plans[-1]] == [q[1] for q, _ in plans[-2]], "Unpaired")
        yield case.truth, y, case.fault, plans


def pinned():
    paths = [HERE/"PROTOCOL.md", HERE/"probe.py", HERE/"experiment.py", HERE/"stress.py",
             PREVIOUS/"world.py", PREVIOUS/"trust.py", PREVIOUS/"results.json",
             world.PREVIOUS/"run.py", world.PREVIOUS/"policy.py", world.PREVIOUS/"faults.json",
             world.PREVIOUS/"results.json", HERE.parent/"automorphic_instruments"/"apparatus.py",
             HERE.parent/"automorphic_instruments"/"inputs.py"]
    return {relpath(p, HERE): sha256(p.read_bytes()).hexdigest() for p in paths}


def evaluate():
    counts = defaultdict(Counter)
    tape = world.tape_state()
    verdicts = sha256()
    gains = []
    presentations = 0
    for seed in world.SEEDS:
        first = Counter()
        rng = Random(seed+SEED_OFFSET)
        for cases in world.stream("coherent", seed, tape):
            for x, y, bad, plans in exposure(cases, rng):
                presentations += 1
                for mode, (physical, independent) in MODES.items():
                    acted = x if physical else y
                    static = x if independent else y
                    for name, plan in zip(probe.NAMES, plans, strict=True):
                        for limit, alarm, n in replay(plan, acted, static, y, mode == "closed"):
                            r = counts[mode, name, limit]
                            r["faults"] += bad
                            r["detected"] += bad and alarm
                            r["false_alarm"] += alarm and not bad
                            r["questions"] += n
                            if name in ("Occupied", "Random", "Directed"):
                                r["actions"] += n
                            if mode == "actuator" and limit == 1 and bad and alarm:
                                first[name] += 1
                            verdicts.update(bytes([int(alarm), n]))
        gains.append([seed, first["Directed"], first["Random"]])
    require(presentations == 32000, "Panel drift")
    rows = []
    for (mode, name, limit), r in counts.items():
        r["wrong"] = r["faults"]-r["detected"]
        r["accepted"] = presentations-r["detected"]-r["false_alarm"]
        r["correct"] = r["accepted"]-r["wrong"]
        r["extra_credits"] = 4*r["questions"]
        require(r["faults"] == 3200 and r["questions"] <= limit*presentations,
                "Count or budget mismatch")
        rows.append([mode, name, limit, *(r[f] for f in FIELDS)])
    primary = counts["actuator", "Directed", 1]
    prior = json.loads((PREVIOUS/"results.json").read_bytes())
    baseline = [dict(zip(prior["columns"], row, strict=True)) for row in prior["rows"]
                if row[:3] == ["coherent", 800, "Challenge"]]
    require(len(baseline) == 1 and baseline[0]["wrong"] == counts["reference", "Level", 1]["wrong"],
            "Previous challenge not reproduced")
    return dict(n=presentations, initial_credits=presentations, tape=world.receipt(tape),
                decisions_sha256=verdicts.hexdigest(), sources=pinned(),
                columns=["mode", "policy", "limit", *FIELDS], rows=rows,
                primary=dict(passed=primary["detected"] > counts["actuator", "Random", 1]["detected"]
                             and primary["false_alarm"] == 0, per_seed_directed_random=gains),
                geometry=stress.check(world.TWINS, world.PREVIOUS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = evaluate()
    raw = (json.dumps(report, sort_keys=True, separators=(",", ":"))+"\n").encode("ascii")
    path = HERE/"results.json"
    if args.write:
        path.write_bytes(raw)
    require(path.read_bytes() == raw, "Measurement drift")
    print("Primary", report["primary"])
    print("Stress", report["geometry"]["summary"])
