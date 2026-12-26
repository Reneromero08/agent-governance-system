"""Replay the frozen synthesis panel, then score against hidden shifts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import gcd, lcm, prod
from pathlib import Path
from random import Random
import sys

import numpy as np

import invent as inv
import rig

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"selective_resolution"))
from run import P, receipt, require, tape_state, transfer

CAP = 97
SATURATED = lcm(*range(2, CAP+1))


def sources():
    files = ("PROTOCOL.md", "experiment.py", "invent.py", "rig.py",
             "../shared_world/results.json", "../shared_world/observer.py",
             "../intervention_calibration/walk.py", "../selective_resolution/faults.json",
             "../selective_resolution/run.py", "../selective_resolution/policy.py",
             "../automorphic_instruments/apparatus.py", "../automorphic_instruments/inputs.py")
    return {f: sha256((HERE/f).read_bytes()).hexdigest() for f in files}


def populations():
    previous = json.loads((HERE.parent/"shared_world"/"results.json").read_bytes())
    require(prod(P) == previous["period"], "Changed historical panel")
    data = json.loads((HERE.parent/"selective_resolution"/"faults.json").read_bytes())
    originals = [x for pair in data["primes"]["twins"] if pair["cap"] == 2 for x in pair["rows"]]
    require(len(originals) == 12, "Changed rows")
    for i, row in enumerate(originals):
        yield "original", i, row, P
    for end in (7, 13, 23, 31):
        for a in (2, 3, 6, 30, 210):
            yield "transfer", a, (a, 2*a+1, 3*a+1), tuple(p for p in P if p <= end)


def shifts(panel, original):
    period = prod(panel)
    next_prime = next(n for n in range(panel[-1]+1, CAP+1) if inv.prime(n))
    if original:
        for k in range(128):
            yield "bounded", k*period, 127*period
    yield "equal", 0, None
    yield "visible", 1, None
    yield "product", period, None
    yield "next_hidden", period*next_prime, None
    yield "dense", lcm(*range(2, panel[-1]+1)), None
    yield "saturated", SATURATED, None
    yield "tight", 0, 1


def admitted(policy, panel, m):
    """Independent oracle for the allowed widths. Never imported by invent."""
    if policy == "Open":
        return True
    if policy == "Next":
        return m > max(panel) and all(m % d for d in range(2, m))
    if policy == "Cascade":
        for p in panel:
            while m % p == 0:
                m //= p
        return m == 1
    return False


def audit(policy, panel, a, delta, bound, old, decision, bought):
    for word, reading in (*old, *bought):
        width = prod(word)
        expected = inv.DARK if gcd(width, a) != 1 else inv.DIFFER if delta % width else inv.MATCH
        require(expected == reading.signal, "Simulator disagrees with divisibility")
        if expected != inv.DARK:
            x, y = reading.roots
            require((x-y) % width == delta % width, "Root mismatch")
    if any(r.signal == inv.DIFFER for _, r in old):
        require(not bought and decision.verdict == inv.DIFFER, "Initial evidence ignored")
        return
    # All matching usable widths exactly characterize the surviving shifts.
    period = lcm(*(prod(w) for w, r in old if r.signal == inv.MATCH))
    for (before, word, status), (program, reading) in zip(decision.steps, bought, strict=True):
        m = prod(word)
        require(before == period and delta % period == 0 and (bound is None or period <= bound),
                "No live witness")
        require((word, status) == (program, reading.signal) and 2 <= m <= CAP and
                admitted(policy, panel, m) and period % m, "Invalid purchase")
        if status == inv.MATCH:
            period = lcm(period, m)
    require(decision.period == period, "Final period drift")
    # Audit the smallest width that could ACTUALLY distinguish these two rows.
    best = next((m for m in range(2, CAP+1) if gcd(a, m) == 1
                 and delta % m and admitted(policy, panel, m)), None)
    if best is not None:
        require(decision.verdict == inv.DIFFER and prod(bought[-1][0]) == best, "Not minimal")
    elif bound is not None and period > bound:
        require(delta == 0 and decision.verdict == inv.ZERO, "Bad certificate")
    else:
        require(decision.verdict == inv.UNKNOWN, "Unwarranted decision")


def purchase_plan(policy, old, bound, buy):
    prior = tuple((w[0], r.signal) for w, r in old)
    bought = []

    def ask(word):
        r = buy(word)
        bought.append((word, r))
        return r.signal

    decision = inv.decide(policy, prior, bound, CAP, ask)
    trace = iter(bought)

    def replay(word):
        recorded, r = next(trace)
        require(word == recorded, "Unpaid program")
        return r.signal

    require(inv.decide(policy, prior, bound, CAP, replay) == decision
            and next(trace, None) is None, "Policy replay drift")
    return decision, bought


def score(r, decision, old, bought):
    r["cases"] += 1
    r[decision.verdict] += 1
    r["expanded"] += bool(bought)
    r["old_dark"] += sum(x.signal == inv.DARK for _, x in old)
    r["new_dark"] += sum(x.signal == inv.DARK for _, x in bought)
    r["new_widths"] += len(bought)
    r["first_detections"] += bool(bought and bought[0][1].signal == inv.DIFFER)
    r["decided_by_one"] += len(bought) <= 1 and decision.verdict != inv.UNKNOWN
    r["old_pulses"] += sum(x.pulses for _, x in old)
    r["old_bits"] += sum(x.bits for _, x in old)
    r["extra_pulses"] += sum(x.pulses for _, x in bought)
    r["extra_bits"] += sum(x.bits for _, x in bought)
    r["max_new_widths"] = max(r["max_new_widths"], len(bought))


def summarize(counts, first, splitting):
    out = {}
    for (kind, policy), data in counts.items():
        for field in (inv.ZERO, inv.DIFFER, inv.UNKNOWN):
            data.setdefault(field, 0)
        data["extra_credits"] = 4*data["extra_pulses"]
        data["old_credits"] = 4*data["old_pulses"]
        row = dict(data, first_programs=first[kind, policy],
                   separating_widths=splitting[kind, policy])
        out.setdefault(kind, {})[policy] = row
    return out


def evaluate():
    tape, rng = tape_state(), np.random.default_rng(811003)
    generators = Random(811001), Random(811002)
    stats, first, splitting = (defaultdict(Counter) for _ in range(3))
    examples = {}
    stream_hash = sha256()
    seals = 0
    for family, index, original, panel in populations():
        raw = json.dumps([original, list(shifts(panel, family == "original"))]).encode("ascii")
        row, cases = json.loads(transfer(raw, rng, tape))
        require(gcd(row[0], row[1]) == 1 and sum(row[:2]) == row[2], "Bad source")
        bank = rig.instrument_bank(CAP, generators)
        reference = {}
        for kind, delta, bound in cases:
            group = kind if kind == "bounded" else family+"_"+kind

            def buy(word):
                return rig.purchase(word, row, delta, bank[prod(word)])

            old = tuple(((m,), buy((m,))) for m in panel)
            for policy in inv.POLICIES:
                decision, bought = purchase_plan(policy, old, bound, buy)
                audit(policy, panel, row[0], delta, bound, old, decision, bought)
                transcript = tuple((word, r.digest) for word, r in (*old, *bought))
                evidence = (transcript, decision)
                stream_hash.update(json.dumps(evidence, separators=(",", ":")).encode("ascii"))
                if kind == "equal":
                    reference[policy] = evidence
                if kind == "saturated":
                    require(reference[policy] == evidence, "Sealed worlds separated")
                    seals += 1
                score(stats[group, policy], decision, old, bought)
                if bought:
                    first[group, policy]["*".join(map(str, bought[0][0]))] += 1
                    if decision.verdict == inv.DIFFER:
                        splitting[group, policy][str(prod(bought[-1][0]))] += 1
                if (family == "original" and index == 0 and
                        (kind != "bounded" or delta == 0) and policy in ("Next", "Open")):
                    examples.setdefault(kind, {})[policy] = dict(
                        steps=decision.steps, final_period=decision.period, verdict=decision.verdict,
                        roots=[r.roots for _, r in bought], pulses=[r.pulses for _, r in bought])
    rows = summarize(stats, first, splitting)
    require(rows["bounded"]["Open"]["cases"] == 1536 and seals == 128, "Missing panel")
    goals = dict(open_resolves_all=rows["bounded"]["Open"][inv.UNKNOWN] == 0,
                 cascade_splits_product=rows["original_product"]["Cascade"][inv.DIFFER] == 12,
                 cascade_splits_next_hidden=rows["original_next_hidden"]["Cascade"][inv.DIFFER] == 12,
                 open_constructs_59=rows["original_dense"]["Open"]["separating_widths"] == {"59": 12})
    return dict(checks=goals, results=rows, first_row=examples, indistinguishable=seals,
                decisions_sha256=stream_hash.hexdigest(), tape=receipt(tape), sources=sources())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE/"results.json"
    data = (json.dumps(result, sort_keys=True, indent=2)+"\n").encode("ascii")
    if args.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "Result drift")
    print(result["checks"])
    for policy, row in result["results"]["bounded"].items():
        print(policy, *(row[k] for k in (inv.DIFFER, inv.ZERO, inv.UNKNOWN,
                                         "first_detections", "new_widths", "extra_pulses")))
