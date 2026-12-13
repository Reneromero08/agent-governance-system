"""Verify both cohorts from physical columns using an independent route calculation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from collections import Counter

from audit_model import (columns, evidence, measured, prediction, training_audit, trial_models)
from audit_routes import availability, best, gaps, tasks, walk
import bank
import fresh
from bank import ARMS, HOME, check, digest, encode, lines, read, seal, source_hashes
from learner import METHODS

OLD = {"3": 7, "5": 31, "7": 127, "9": 511, "sparse": 37}
OTHER = {"6": 63, "148": 274, "013579": 683, "age9": 512}


def episode(attempt, point, model, past, tables, replies, k, slope, counts, second):
    boards = [tables[i][2] for i in range(92, 96)]
    patterns = [tables[i][3] for i in range(92, 96)]
    gap = attempt["gap"]
    needs = tasks(past, gap, 4)
    check(point["gap"] == gap and point["live"] == [sum(len(bits) == t for _, bits in needs)
                                                    for t in range(1, 5)], "Wrong eligibility")
    check(point["winning"] == availability(needs, boards, replies), "Wrong exact uniform score")
    if not second:
        numerators, total = prediction(model, patterns[0], boards[0], slope)
        check(attempt["first"] == numerators and attempt["total"] == total, "Incorrect first forecast")
        squared = sum((n-y*total)**2 for n, y in zip(numerators, replies[0], strict=True))
        check(point["brier"] == squared/(16*total**2), "Wrong prediction penalty")
        expected = set(METHODS)
    else:
        mode = "forecast" if 2*len(model[0])*model[1] > evidence(model) else "cover"
        check(attempt["switch"] == point["mode"] == mode and
              point["actions"]["switch"] == point["actions"][mode], "Wrong switch")
        expected = {"split", "equal", "forecast", "cover"}
    check(set(attempt["methods"]) == expected, "Missing comparator")
    if point["arm"] == "fair":
        upper, uniform = best(needs, boards)
        report = point["fair"]
        check(report["optimal"] == upper and report["uniform"] == uniform and report["bound"] ==
              min(16, sum(2**(4-len(path)) for _, path in needs)), "Fair limit mismatch")
        if second:
            check(report["scores"]["switch"] == report["scores"][mode], "Wrong fair switch")
        counts["fair_cases"] += 1
    for kind, trace in attempt["methods"].items():
        args = (needs, k, past, model, slope, boards, patterns, kind)
        success = walk(*args, trace=trace, answers=replies, gap=gap)
        metrics = point["actions"][kind]
        check(success == metrics["solved"] and len(trace["path"]) == metrics["cost"], "Wrong path outcome")
        counts["path_steps"] += len(trace["path"])
        if kind == "cover":
            counts["relabeled"] += len(trace["path"])
        if point["arm"] == "fair":
            check(walk(*args) == report["scores"][kind], "Wrong conditional policy score")
    counts["challenges"] += 1


def audit_bank(second, limit=None):
    schedules = {**OLD, **OTHER} if second else OLD
    raw = fresh.blocks() if second else bank.blocks()
    log = lines("actions.jsonl" if second else "decisions.jsonl")
    scores = lines("cover_scores.jsonl" if second else "scores.jsonl")
    counts = Counter()
    slope = read("fit.json")["agreements_quarters"]
    for (s, rows), entry in zip(raw, log, strict=True):
        check(s == entry["s"], "Reordered streams")
        tables = columns(s, rows)
        for arm in ARMS:
            paid, replies = measured(s, rows, tables, arm)
            check(paid == entry["purchases"][arm], "Wrong calibration signs")
            models = dict(trial_models(paid, tables, slope))
            first, final = gaps(paid, schedules.values(), not second)
            for name, k in schedules.items():
                trials = entry["outcomes"][arm][name]
                anticipated = [first[k]] if k in first else []
                if second:
                    attempts = [trials] if trials else []
                else:
                    check(trials["open_final"] == len(final[k]), "Incorrect old endpoint")
                    if len(final[k]) == 1 and (60, final[k][0]) not in anticipated:
                        anticipated.append((60, final[k][0]))
                    attempts = trials["attempts"]
                check(anticipated == [(a["n"], a["gap"]) for a in attempts], "Wrong stopping event")
                for i, a in enumerate(attempts):
                    point = next(scores)
                    n = a["n"]
                    check((point["s"], point["arm"], point["name"], point["n"]) ==
                          (s, arm, name, n), "Score order mismatch")
                    if second:
                        check(point["group"] == ("new" if name in OTHER else "original"), "Wrong cohort")
                    else:
                        check(point["primary"] == (i == 0) and point["final"] == (n == 60), "Endpoint drift")
                    episode(a, point, models[n], paid[n-10:n], tables, replies, k, slope, counts, second)
        counts["streams"] += 1
        if counts["streams"] % 96 == 0:
            print("Audited streams", second, counts["streams"], flush=True)
        if limit is not None and counts["streams"] >= limit:
            return counts
    check(next(scores, None) is None, "Unaccounted score")
    if second:
        check(read("actions.json")["relabelings"] == counts["relabeled"], "Relabeling count")
    return counts


def audit(write=False):
    training_audit()
    first = audit_bank(False)
    second = audit_bank(True)
    hashes = source_hashes(HOME, ["cover_results.json", "audit.py", "audit_routes.py", "audit_model.py",
                                "../anonymous_memory/audit_memory.py", "../anonymous_memory/audit_states.py"])
    record = dict(hashes=hashes, first=first, second=second)
    seal("audit.json", encode(record), write)
    print("Independent audit", digest("audit.json"), first, second, flush=True)
