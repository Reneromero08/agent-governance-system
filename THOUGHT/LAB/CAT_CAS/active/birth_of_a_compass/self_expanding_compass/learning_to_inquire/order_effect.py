"""Separate the effect of starting near the last rule from neural tie ordering after scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from fractions import Fraction

from inquiry_base import FIRST, HOME, SOURCE, check, checked
from inquiry_core import BASE, WORDS, priority, reopen, unpack
from inquiry_update import batch
from panels_inquiry import cases
from plan_inquiry import Planner, menu
from meter_inquiry import committed
from learning_to_inquire.run import LINEAGE, BLIND


def distance(p, q):
    return sum(abs(a-b) for a, b in zip(p,q,strict=True))


def inspect(start, scores, winners):
    order = sorted(range(len(WORDS)), key=lambda i:(distance(start, WORDS[i]), -scores[i], i))
    hit = next(i for i in order if i in winners)
    return order[:order.index(hit)+1]


def expectation(start, winners):
    d = [distance(start, p) for p in WORDS]
    best = min(d[i] for i in winners)
    first = sum(k<best for k in d)
    n = d.count(best)
    success = sum(d[i]==best for i in winners)
    return first+Fraction(n+1, success+1)


def run():
    lineage, sealed = checked("lineage.json", LINEAGE), checked("blind.json", BLIND)
    prior = (HOME/SOURCE).read_bytes()
    pin = FIRST
    original = priority(reopen(prior, pin)[0]["weights"])
    for rd, row in enumerate(lineage["rounds"],1):
        parent, _ = reopen(prior, pin)
        prior, pin = (HOME/f"reader{rd}.holo").read_bytes(), row["pin"]
        obj, codes = reopen(prior, pin)
        historical = obj["events"][-1]["data"]
        reset = committed(sealed["rounds"][rd-1])["reset"]
        _, patterns = unpack(codes[rd])
        previous = unpack(codes[rd-1])[0]
        planners = [Planner(menu(case)) for case in cases(rd, 0, 24)]
        grades = [batch(planners, p, patterns)[0] for p in WORDS]
        winners = [i for i, item in enumerate(grades) if item["solved"]==24]
        native = priority(parent["weights"])
        keep = inspect(previous, native, winners)
        fresh = inspect(BASE, original, winners)
        for traced, order in [(historical,keep), (reset,fresh)]:
            check(traced["candidates"] == [dict(grades[i], instruction=list(WORDS[i])) for i in order],
                  "Reconstruction changed proposal order")
        print(rd, "perfect", len(winners), "attempts", len(keep), len(fresh),
              "start inherited / priority reset", len(inspect(previous, original, winners)),
              "start reset / priority inherited", len(inspect(BASE, native, winners)),
              "expected after random tie ordering", expectation(previous, winners),
              expectation(BASE,winners), "same order",
              sorted(range(108),key=native.__getitem__)==sorted(range(108),key=original.__getitem__))


if __name__ == "__main__":
    run()
