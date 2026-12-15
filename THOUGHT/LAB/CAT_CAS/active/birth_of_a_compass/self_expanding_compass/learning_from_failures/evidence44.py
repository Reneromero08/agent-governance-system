"""Regenerate a purchased transcript without exposing grader channels to induction.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "learning_to_audit"
sys.path.insert(1, str(OLD))
from books43 import halves, pick, historical, require, pin
from practice43 import replay, RAW, SIMPLE, RESET
from worlds43 import PRIMARY, PREFIX, FUTURE, orders, BAGS
from evaluate43 import checksum
from run43b import START
from run43 import sources

PINS = {
    "reader43.holo": "f11db6df99276851043c21ca67cce2cb03a21d66045a0a9bc50b69cb994ecebd",
    "revision43b.holo": "20f065e1bd69034265097056c0df58460a652fbd267826c88f7c83ee855d96b8",
    "clocks43b.holo": "0f78a58f3fdb8ec1028be530832b9e154335c2a10668a5ad28826133b243b7a5",
    "transfer43b.holo": "56bc59762df869fab07b1dcf4ff4ca664a0ef8d1566ff2c1b80ad2403266b0f3",
}
NAMES = ("learn", "original", "onebit", "reset", "simple", "enabled")


def previous(name):
    path = OLD / name
    require(pin(path) == PINS[name], "previous evidence changed")
    return json.loads(path.read_bytes())["geometry"]["coordinates"]


def exposed():
    scores = previous("transfer43b.holo")["scores"]
    require(len(scores) == BAGS and all(set(s) == set(NAMES) for s in scores), "comparison set")
    indices = [i for i, row in enumerate(scores) if not any(row.values())]
    require(len(indices) == 17, "wrong failure cohort")
    return indices


def masked_replay(book, instruction):
    cost, trail, clock, work = replay(book, RAW, instruction)
    hidden = [(None, None, {a: f}, {a: s}) for a, s, f in trail]
    bill, again, replica, work2 = replay(hidden, RAW, instruction)
    require((bill, again, replica.events, work2) == (cost, trail, clock.events, work), "unpaid input")
    return cost, trail, clock


def training(instruction):
    require(previous("reader43.holo")["inputs"] == sources(), "Reader 43 source drift")
    logs = previous("clocks43b.holo")["archive"]
    code, rule, *_ = historical()
    records, paid = [], 0
    for i in exposed():
        seed = START + 10*i
        base = halves(seed, PREFIX, code, rule)
        for kind, sides in orders(seed):
            if kind not in PRIMARY:
                continue
            _, book = pick(base, sides[:PREFIX])
            cost, trail, clock = masked_replay(book, instruction)
            old = logs[i][kind]
            require(checksum(trail) == old["trials"]["learn"]["trace"]
                    and clock.export() == old["trials"]["learn"]["program"]
                    and cost == old["cost"]["learn"], "not a paid history")
            paid += cost
            records.append(trail[:-1])
    require(len(records) == 51 and all(len(x) == 639 for x in records), "shape")
    return records, paid
