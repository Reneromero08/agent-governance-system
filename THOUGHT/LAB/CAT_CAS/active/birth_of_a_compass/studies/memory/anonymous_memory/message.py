"""Prepare a joint predictive state without a destination policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from functools import lru_cache
from calibration import View
from handoff import frozen
from observers import RULES, WORDS, FULL, label
from tapes import (HOME, blocks, check_file, digest, encode, journal, plan, public,
                   require, source_hashes)


@lru_cache(maxsize=8)
def combine(partitions):
    """Build the minimal joint states from the five learned class tables."""
    require(all(len(p) == WORDS for p in partitions), "Missing histories")
    classes = label(zip(*partitions, strict=True))
    steps = {}
    for w, c in enumerate(classes):
        step = (classes[(2*w)&FULL], classes[(2*w+1)&FULL])
        require(steps.setdefault(c, step) == step, "Joint update depends on history")
    return classes, tuple(steps[j] for j in range(len(steps)))


def machine_for(fitted):
    return combine(tuple(tuple(a["states"]) for a in fitted["fits"][0]))


def update(state, machine, failures):
    return [machine[c][failures >> h & 1] for h, c in enumerate(state)]


def send(initial, steps, purchases):
    state = [initial]*96
    for failures in purchases:
        state = update(state, steps, failures)
    width = (len(steps)-1).bit_length()
    return sum(c << (i*width) for i, c in enumerate(state)).to_bytes(12*width, "little")


def receive(packet, change, n):
    width = (n-1).bit_length()
    require(len(packet) == 12*width and sorted(change) == list(RULES), "Wrong header")
    code = int.from_bytes(packet, "little")
    answer = [None]*96
    for j in change:
        c = code & ((1 << width)-1)
        require(c < n, "Unknown class")
        answer[j] = c
        code >>= width
    return answer


def prepare(write=False):
    require(digest("LATE.md") == "d9fef38eeccd5b1f59d61a666470fed44c4758d902e06332cd1e550ab8cca315"
            and digest("results.json") == "66a6f0964535cada9cb68a5f932d3a3ab9011414e9a5d2f86898db5a4b98a7f0"
            and digest("atlas.json") == "429ceed1d5ed5f10b1e8aa4248f8cdd5878a36a8ed394af607bd035e1060b848",
            "Changed later question")
    units, machines = [], set()
    for (s, rows), fitted in zip(blocks(), frozen(), strict=True):
        classes, steps = machine_for(fitted)
        machines.add((classes, steps))
        rule = plan(s)["b"]
        readings = []
        for row in rows[78:88]:
            words = public(row)
            readings.append(View(s, 0, row, words).mismatches(words[rule], row["q"]))
        packet = send(classes[0], steps, readings)
        require(len(packet) == 60, "Message size changed")
        units.append(dict(s=s, packet=packet.hex()))
    require(len(machines) == 1, "Different joint dictionaries")
    check_file("messages.jsonl", journal(units), write)
    hashes = source_hashes(HOME, ["message.py", "LATE.md", "atlas.json", "messages.jsonl"])
    check_file("sender.json", encode(dict(hashes=hashes, classes=classes, steps=steps,
                                          bytes_per_message=60, messages=len(units))), write)
    print("Frozen messages", digest("sender.json"), len(units), len(steps), "states")
