"""Offer only the purchased packets and record the decisions before evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from buyer import ARMS, CAP, recommend
from source import HOME, POPULATIONS, REPS, check, digest, encode, journal, lines, read, seal, source_hashes

LOCK = {
    "tape.json": "f4767468638785b801fcefdde870ebed41212994f1d462cc467fbed50937b559",
    "buyer.py": "039b92a853b5ba23efd69b9a11eb3761d65c1924996d9af6338d72dff23d64af",
}


def interact(arm, events):
    trace = []
    budget = CAP
    def purchase(menu):
        nonlocal budget
        check(type(menu) is int and 0 < menu < 8, "Invalid menu")
        budget -= menu.bit_count()
        check(budget >= 0, "Overspent")
        outcome = int(events[len(trace)]) & menu
        trace.append(str(menu)+str(outcome))
        return outcome
    answer, reason = recommend(arm, purchase)
    return [answer, reason, "".join(trace)]


def simulate(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Unregistered model or acquisition")
    check(digest("records.jsonl") == read("tape.json")["records"], "Changed potential outcomes")
    decisions = []
    for i, (idx, _, events) in enumerate(lines("records.jsonl")):
        check(i == idx and len(events) == CAP, "Wrong stream")
        decisions.append([idx, *[interact(arm, events) for arm in ARMS]])
    check(len(decisions) == REPS*len(POPULATIONS), "Missing test condition")
    seal("decisions.jsonl", journal(decisions), write)
    hashes = source_hashes(HOME, [*LOCK, "experiment.py", "decisions.jsonl"])
    seal("decisions.json", encode(dict(hashes=hashes, arms=ARMS, runs=len(decisions))), write)
    print("Decisions", digest("decisions.json"), flush=True)
