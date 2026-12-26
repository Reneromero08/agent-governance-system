"""Replay purchases, register the bank and attach each response path to its primary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

from inspection import PIVOTS, SETTINGS, answer, require
from predicate import report
from synthesis import decide

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"composition_audit"
sys.path.insert(0, str(PREVIOUS))
import outliers
from outliers import bench, peers, pop, resilient


def bank(digest):
    rows, members, setup = outliers.prepare(digest)
    saved = json.loads((PREVIOUS/"outliers.json").read_bytes())
    require(json.loads(json.dumps(setup)) == saved["inventory"], "Registration mismatch")
    require(len({idx for block in members.values() for idx, _ in block}) == 93,
            "Overlapping observers")
    return rows, members, setup


def hard_instances(rows, members):
    # Choose all 93 private worlds simultaneously for each of the 62 settings.
    # Each copy uses inputs z,z and an entire permutation scaled by an odd unit.
    proof, tally = sha256(), Counter()
    for t, block in members.items():
        for idx, sign in block:
            a, b, _ = rows[idx]
            z = (-b*pow(a, -1, 64)) % 64
            require(z == (32*sign-t) % 64, "Bad origin")
            values, opposite = {}, set()
            for d, primary in SETTINGS:
                residual = (z+d+primary) % 64
                base = residual & -residual
                u = residual//base if base else 1
                law = bytes((u*j) % 64 for j in range(64))
                require(len(set(law)) == 64 and u % 2 == 1 and
                        (u*base-residual) % 64 == 0, "Invalid orbit")
                proof.update(bytes((idx, z, d+15, primary, base))+law)
                values[d, primary] = base
                if (d-t) % 2:
                    opposite.add(base)
                tally["worlds"] += 1
            require(opposite == {1}, "Parity leak")
            require([d for d in PIVOTS if values[d, 0] != values[d, 32]] == [t],
                    "Unregistered split")
            tally["copies"] += 1
    return dict(counts=tally, sha256=proof.hexdigest())


def pulse_trials(tree, paths, rows, members, digest):
    operands, wiring = Random(2381000), Random(2381001)
    totals, clean, prior, depths, shifts = (Counter() for _ in range(5))
    traces = {}
    for (d, a), variants in paths.items():
        traces[d, a] = []
        for flip, expected in variants.items():
            # Assign the same bank to both strategies in the clean comparison.
            pair = [tuple(operands.randrange(64) for _ in range(2)) for _ in rows]
            law = [tuple(wiring.sample(range(64), 64)) for _ in rows]
            log, used = [], set()

            def contact(t, copy, code):
                idx, sign = members[t][copy]
                require(idx not in used, "Duplicate instrument")
                used.add(idx)
                offset = d+a
                if (t, copy) == flip:
                    delta = next(k for k in range(1, 64)
                                 if answer(t, code, offset+k) != answer(t, code, offset))
                    shifts[delta] += 1
                    offset += delta
                result, cost, _ = peers.operate(
                    rows[idx], law[idx], pair[idx], offset,
                    lambda ask: report(code, sign, ask), digest)
                require(result == answer(t, code, offset), "Incorrect physical predicate")
                log.append((t, copy, code, result))
                totals.update(cost)
                if flip is None:
                    clean.update(cost)
                return result

            verdict = decide(tree, contact)
            require(tuple(log) == expected and 32*verdict == a, "Reply path divergence")
            traces[d, a].append(tuple(log))
            depths[len(log)] += 1
            totals.update(cases=1, bits=len(log), correct=1)
            if flip is None:
                clean.update(cases=1, bits=len(log))

                def compare(q, copy):
                    idx, sign = members[q.pivot][copy]
                    result, cost, _ = peers.operate(
                        rows[idx], law[idx], pair[idx], d+a,
                        lambda ask: resilient.reply(q, sign, ask), digest)
                    prior.update(cost)
                    prior.update(bits=1)
                    return result

                require(resilient.correct(compare) == (a == 0), "Prior strategy drift")
                prior.update(cases=1)
    require(sum(shifts.values()) == clean["bits"] == totals["cases"]-62,
            "Incomplete physical fault coverage")
    return traces, dict(totals=totals, depths=depths, clean=clean,
                        previous_clean=prior, offset_changes=shifts)


def combine(tree, traces):
    saved = json.loads((PREVIOUS/"identity.json").read_bytes())
    baseline, tape = sha256(), pop.tape_state()
    own, before, totals, classes = (Counter() for _ in range(4))
    for _, device, plan, family, pair, c in peers.stream(baseline, tape, own, before):
        j = peers.bit.question(family, plan, device.zero)
        totals["primary_trials"] += 1
        if j is None:
            continue
        totals["disputed"] += 1
        a = c % 64
        classes[a] += 1
        truth = tuple(device.live.measure(x) for x in (*pair, -c))
        for d in PIVOTS:
            totals["primary_drift_pairs"] += 1
            for log in traces[d, a]:
                replay = iter(log)

                def contact(t, copy, code):
                    u, n, k, bit = next(replay)
                    require((u, n, k) == (t, copy, code), "Primary routing mismatch")
                    return bit

                verdict = decide(tree, contact)
                require(next(replay, None) is None, "Trailing messages")
                selected = peers.bit.refine(family, device.zero, j, 1-verdict)
                require(selected == (truth,), "Failed identity or input recovery")
                totals["replays"] += 1
                totals["exact"] += 1

    require(baseline.hexdigest() == saved["results_sha256"] and
            saved["tape"] == pop.receipt(tape) and saved["setup"] == before and
            all(own[k] == saved["total"][k] for k in own), "Primary baseline drift")
    require(totals["primary_trials"] == 912 and totals["disputed"] == 576 and
            totals["primary_drift_pairs"] == 576*31, "Primary coverage")
    return dict(counts=totals, primary_bit=classes, own=own, setup=before,
                tape=pop.receipt(tape), sha256=baseline.hexdigest())
