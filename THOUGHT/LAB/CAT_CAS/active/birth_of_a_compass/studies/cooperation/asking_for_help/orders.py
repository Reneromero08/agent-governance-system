"""Fit on two archives and seal purchases before scoring the new cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from collections import defaultdict
from random import Random

from panels import (DEV, HOME, TEST, TRAIN, cases, check, digest, encode, journal, read,
                    seal, source_hashes, verify_inputs)
from policy import FIRST, WIDTHS, gate_keys, learn, menu, plan, quote, values

RATES = (0, 1, 2, 4)  # bit errors per four transmissions
TAPE = "2fe02260401384331772d3d8c53166cead991c80dcfe559dc4b752626c1c58f7"


def pilots(s):
    rng = Random(5840000000+s)
    return [sum(rng.randrange(4) < rate for _ in range(32)) for rate in RATES]


def gross(v, pair, errors, rate):
    # Exactly integrate the four equally likely channel events.
    a, b = divmod(pair, 16)
    low, high = sorted((v[a], v[b]))
    p = 4-rate if errors > 16 else rate
    return (4-p)*high + p*low


def fit(write=False):
    verify_inputs()
    model, counts = learn((a, m) for s, t, a, m, z in cases(TRAIN))
    gates = defaultdict(lambda: [0, 0])
    for s, t, first, middle, _ in cases(DEV):
        errors = pilots(s)
        scores = values(first, middle)
        for n in FIRST:
            current = menu(first[:n])
            for k, v in zip(WIDTHS, scores, strict=True):
                for rate, e in zip(RATES, errors, strict=True):
                    solo, pair, _ = quote(current, model[str(k)], e)
                    diff = gross(v, pair, e, rate)-4*v[solo]
                    for name in gate_keys(n, k, e, max(current[0])):
                        gates[name][0] += diff
                        gates[name][1] += 1
    check(sum(x[1] for x in gates.values()) == 2*len(DEV)*32*40, "Missing pilot conditions")
    names = ["orders.py", "policy.py", "PROTOCOL.md", "panels.py", "../steering_inquiry/signal.json",
             "../steering_inquiry/records.jsonl", "../steering_inquiry/fresh.jsonl"]
    hashes = source_hashes(HOME, names)
    seal("fit.json", encode(dict(hashes=hashes, model=model, counts=counts, gates=gates)), write)
    print("Fitted", digest("fit.json"), len(gates), "cells", flush=True)


def check_file(name):
    frozen = read(name)
    check(source_hashes(HOME, frozen["hashes"]) == frozen["hashes"], "Input drift "+name)
    return frozen


def freeze(write=False):
    check(digest("tape.json") == TAPE, "Different measurement")
    f = check_file("fit.json")
    def orders():
        for s, t, first in cases(TEST, first_only=True):
            for n in FIRST:
                for e in pilots(s):
                    yield [s, t, n, e, plan(first[:n], e, f["model"], f["gates"])]
    seal("orders.jsonl", journal(orders()), write)
    hashes = source_hashes(HOME, ["orders.jsonl", "fit.json", "tape.json"])
    seal("locked.json", encode(dict(hashes=hashes, opportunities=len(TEST)*32*40,
                                    fields=["single", "pair", "ask", "pooled_pair", "pooled_ask",
                                            "width_ask", "balance_ask"])), write)
    print("Orders locked", digest("locked.json"), flush=True)
