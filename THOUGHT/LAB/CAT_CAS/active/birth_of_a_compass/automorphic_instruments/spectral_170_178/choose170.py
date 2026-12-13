"""Reallocate prime measurements using only anonymous triples and warning bits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
import numpy as np

from band170 import COUNT, HERE, load, pins, previous, record, require
from observe170 import EXTRA, STEPS, TEN, a, origin
from guess170 import GUESSES, INF, guesses, pair, waves
from complete170 import COMPLETED
from strict_match import comparison

SEALED = HERE/"decisions.json"
POLICIES = ("joint", "match", "warning", "adjacent", "separated", "public",
            "10", "11", "13", "16", "imputed", "repair")


def warn(x):
    return not x["valid"] or x["gap"] is None or x["gap"] > a.LIMIT


def send(bits, seed):
    data = np.asarray(bits, dtype=float)
    recovered, receipt = previous.borrow(data, np.random.default_rng(seed))
    require(recovered.tolist() == data.tolist() and set(bits) <= {0, 1}, "Channel")
    # An all-zero message need not disturb any tape positions.
    return list(map(int, recovered)), receipt


def select_pairs(first, readings, arm):
    paired = {j for _, j in first["pairs"]}
    ranked = sorted(range(len(readings)),
                    key=lambda j: (j in paired, -first["nearest"][j], j))
    if arm == "public":
        return ranked[:55], dict(rank=ranked, bits=[])
    tail = ranked[1:]
    if arm == "adjacent":
        left, right = tail[::2], tail[1::2]
    else:
        left, right = tail[:54], tail[54:]
    pairs = list(zip(left, right, strict=True))

    def priority(j):
        row = readings[j]
        return (j not in paired, not row["valid"], INF if row["gap"] is None else row["gap"])

    # The public order resolves ties. The buyer sees a single bit per pair.
    bits, receipt = send([int(priority(y) > priority(x)) for x, y in pairs], 538087)
    chosen = [ranked[0]]+[p[b] for p, b in zip(pairs, bits, strict=True)]
    require(len(set(chosen)) == 55 and len(bits) == 54, "Placement size")
    return chosen, dict(rank=ranked, bits=bits, receipt=receipt)


def decide(arm, wave, read):
    """Neither labels, radii, fourth coordinates nor a full panel bank enter here."""
    require(len(wave) == COUNT and arm in POLICIES, "Arm")
    rounds, placement, reject = [], {}, []
    if arm.isdigit():
        budgets = [arm]*COUNT
        current = [read(j, arm) for j in range(COUNT)]
    elif arm in ("imputed", "repair"):
        budgets = ["imputed"]*COUNT
        current = [read(j, "imputed") for j in range(COUNT)]
        if arm == "repair":
            for j, r in enumerate(current):
                if r["ask"]:
                    budgets[j] = "11"
                    current[j] = read(j, "11")
    else:
        budgets = ["10"]*COUNT
        current = [read(j, "10") for j in range(COUNT)]
        if arm in ("adjacent", "separated", "public"):
            start = pair(wave, [x["eight"] for x in current])
            chosen, placement = select_pairs(start, current, arm)
            for j in chosen:
                budgets[j] = "11"
                current[j] = read(j, "11")
        else:
            feedback = [0]*COUNT
            fresh = list(range(COUNT))
            while True:
                ranking = pair(wave, [x["eight"] for x in current])
                missing = sorted(set(range(COUNT))-{j for _, j in ranking["pairs"]})
                blocked = set(missing) if arm != "warning" else set()
                message = {}
                if arm != "match":
                    bits, receipt = send([int(warn(current[j])) for j in fresh],
                                         [538088, len(rounds)])
                    message = dict(bits=bits, receipt=receipt)
                    for j, bit in zip(fresh, bits, strict=True):
                        feedback[j] = bit
                    blocked.update(j for j, hit in enumerate(feedback) if hit)
                extra = [j for j in sorted(blocked) if budgets[j] != str(STEPS[-1])]
                rounds.append(dict(cost=sum(map(int, budgets)), missing=missing,
                                   warnings=[j for j, hit in enumerate(feedback) if hit],
                                   extra=extra, **message))
                if not extra:
                    reject = sorted(blocked)
                    break
                for j in extra:
                    budgets[j] = str(STEPS[STEPS.index(int(budgets[j]))+1])
                    current[j] = read(j, budgets[j])
                fresh = extra
    final = pair(wave, [x["eight"] for x in current])
    assigned = [p for p in final["pairs"] if p[1] not in reject]
    return dict(budgets=budgets, rounds=rounds, blocked=reject, placement=placement,
                eligible=final["eligible"], pairs=assigned)


def bank():
    first, extra, filled = map(load, (TEN, EXTRA, COMPLETED))
    require(first["sources"] == extra["sources"] == origin()
            and filled["sources"] == pins(*filled["sources"]), "Observation drift")
    full = []
    for x, y, z in zip(first["rows"], extra["rows"], filled["rows"], strict=True):
        readings = {**x, **y, "imputed": z}
        for n in STEPS:
            row = readings[str(n)]
            require(row["n"] == n and comparison(row["six"], row["eight"], 3) == row["gap"]
                    and row["valid"] == (max(row["fits"][-1][k] for k in ("training", "held_out"))
                                         <= 1e-6), "Flag mismatch")
        for row in readings.values():
            receipt = row["receipt"]
            require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Tape drift")
        full.append(readings)
    require(len(full) == COUNT, "Count")
    return full


def replay(arm, wave, full):
    paid = {}

    def read(j, name):
        require((j, name) not in paid, "Duplicate read")
        row = full[j][name]
        paid[j, name] = {k: row[k] for k in ("eight", "valid", "gap", "ask") if k in row}
        return paid[j, name]

    decision = decide(arm, wave, read)
    repeated = decide(arm, wave, lambda j, name: paid[j, name])
    require(decision == repeated, "Unused prefix affected the decision")
    budgets = [10 if n == "imputed" else int(n) for n in decision["budgets"]]
    actual = [max(10 if n == "imputed" else int(n) for k, n in paid if k == j)
              for j in range(COUNT)]
    require(actual == budgets, "Payment mismatch")
    fits = sum(1 if n == "imputed" else len(full[j][n]["fits"]) for j, n in paid)
    diagnostics = sum(n == "10" for j, n in paid) if arm in ("adjacent", "separated") else (
        len(paid) if arm in ("joint", "warning") else 0)
    bits = len(decision["placement"].get("bits", []))+sum(len(r.get("bits", []))
                                                            for r in decision["rounds"])
    return dict(**decision, coefficients=sum(actual), fits=fits, reads=len(paid),
                triple_scans=len(paid)+diagnostics, feedback_bits=bits)


def seal():
    frozen = pins("choose170.py", "guesses.json", "ten.json", "extra.json", "completion.json",
                  "waves.json", "PROTOCOL.md", "COMPLETION.md", "../../placement_advice/proof.json")
    wave, full = waves(), bank()
    require(guesses() == load(GUESSES), "Guesses drifted")
    policies = {arm: replay(arm, wave, full) for arm in POLICIES}
    require(policies["10"]["pairs"] == load(GUESSES)["pairing"]["pairs"]
            and frozen == pins(*frozen), "Ten-prime assignment drift")
    return dict(sources=frozen, policies=policies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = seal()
    record(SEALED, output, args.write)
    for name, choice in output["policies"].items():
        print(name, choice["coefficients"], len(choice["pairs"]), "assigned")
