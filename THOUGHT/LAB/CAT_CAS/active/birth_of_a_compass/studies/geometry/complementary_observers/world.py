"""Measure complementary buttons and evaluate the resulting words on the tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "geometry_of_knowability"))
from atlas import INPUTS, MAPS, act, inverse, require
from panels import Bench
from learn import apply, identify, local, observe, receive, send

A = (2, 3, -1, 4)
B = (2, 3, 4, -1)
ORIGIN = (1, 2, 3, 4)
ANCHORS = tuple(zip(*((1, i, j) for i, j in product((1, -1), repeat=2)), strict=True))
FRAMES = tuple(Random(31700).sample(MAPS, len(MAPS)))


def route(word, a=A, b=B):
    state = ORIGIN
    for letter in word:
        state = act({"A": a, "B": b}[letter], state)
    return state


def response(r, m):
    return act(inverse(m), act(r, m))


def measure(bench, name, button, code):
    # code maps one local receiver alphabet to the shared physical ports.
    x = tuple(act(inverse(code), s) for s in ANCHORS)
    out = []
    for frame in FRAMES:
        operation = response(button, act(frame, code))
        out.append(tuple(bench.read(name, (operation,), s) for s in x))
    return x, tuple(out)


def session(buttons, seeds):
    bench = Bench()
    labels = []
    for frame in FRAMES:
        y = bench.read("query", (frame,), INPUTS[0])
        labels.append(int(y[0] == y[1]))
    panels = tuple(measure(bench, name, r, Random(seed).choice(MAPS))
                   for name, r, seed in zip(("one", "two"), buttons, seeds, strict=True))
    audit = bench.receipt()
    require(audit["trials"] == dict(query=6144, one=18432, two=18432), "Budget")
    return tuple(labels), panels, audit


def acquire():
    audits, models = {}, {}
    for name, button, seed in (("only_A", A, 31701), ("only_B", B, 31702)):
        truth, (first, second), audits[name] = session((button, act(button, button)), (seed, seed))
        single = local(first)
        require(local(second) == tuple(apply(t, t) for t in single), "Local power mismatch")
        models[name] = {name[-1]: single}
    truth, (aa, bb), audits["central"] = session((A, B), (31703, 31703))
    models["central"] = dict(A=local(aa), B=local(bb))
    packets = {}
    for name, pair in (("team", (31704, 31705)), ("recoded", (31706, 31701))):
        labels, (aa, bb), audits[name] = session((A, B), pair)
        require(truth == labels and aa[0] != bb[0], "Mismatched labels or identical codes")
        payload = send(bb)
        models[name] = dict(A=local(aa), B=receive(payload, aa[0], len(labels)))
        packets[name] = dict(bits=8*len(payload), sha256=sha256(payload).hexdigest())
        if name == "team":
            reverse = send(aa)
            models["reverse"] = dict(A=receive(reverse, bb[0], len(labels)), B=local(bb))
            packets["reverse"] = dict(bits=8*len(reverse), sha256=sha256(reverse).hexdigest())
    return models, truth, dict(audits=audits, packets=packets)


def tape_check(programs, discovery, labels, predicted):
    bench = Bench()
    # Verify one unseen preparation for each program. Separately execute
    # the selected mixed program on three new preparations for every frame.
    extra = tuple(tuple(-i for i in x) for x in ANCHORS)
    def read(word, frame, x, name):
        ops = tuple(response({"A": A, "B": B}[s], frame) for s in word)
        y = bench.read(name, ops, x)
        require(y == act(response(route(word), frame), x), "Physical word mismatch")
        return y
    for i, word in enumerate(programs):
        read(word, FRAMES[i % len(FRAMES)], extra[0], "word")
    answers = [identify(extra, [read(discovery, f, x, "discovery") for x in extra])
               for f in FRAMES]
    require(observe(answers, labels) == predicted, "Tape disagreed with forecast")
    return bench.receipt()
