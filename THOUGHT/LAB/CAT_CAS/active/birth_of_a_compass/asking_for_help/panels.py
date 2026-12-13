"""Acquire restored sign panels and supply the buyer only the present observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

HOME = Path(__file__).resolve().parent
PREV = HOME.parent / "steering_inquiry"
LAB = HOME.parents[3]
sys.path.insert(0, str(LAB))
from CAT_CAS._lib.compass_beliefs import translations, visible
from CAT_CAS._lib.compass_generation import COMPASS, TEMPLATES, generate
from CAT_CAS._lib.compass_measurements import Measurements
from CAT_CAS._lib.compass_panels import faces
from CAT_CAS._lib.compass_replay import encode, journal, ordered_rows, source_hashes

TRAIN, DEV, TEST = range(3000, 3384), range(3400, 3784), range(4000, 4192)
SEED = 5800000000
PINS = {
    "PROTOCOL.md": "dd4b529b45df2f988fd21c606f7b49684dbd93713388e3040a3265594bec9790",
    "../steering_inquiry/SHA256SUMS": "0d7fdb5fff19f9b1118cdd0c2a272a5e747806ecded86fb774e2e52b3d5a511e",
    "../steering_inquiry/signal.json": "0b9589922fea2cf9aa993ceab3c1e2c0b5dc30c982c32ca951cb25081c0b49d7",
    "../steering_inquiry/records.jsonl": "95bcb662183aab3e2c42ec1a0f6590a95c9dc941cd43158a8c5c50ab9e8e025a",
    "../steering_inquiry/fresh.jsonl": "126c01626d3fd29199f9e6f742ddd40dfc0750f348781fad665defb9e65342c9",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def seal(name, raw, write=False):
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes() == raw, "Different evidence "+name)


def verify_inputs():
    check(source_hashes(HOME, PINS) == PINS, "Protocol or input changed")
    graph = Measurements()
    graph.record(COMPASS/PREV.name/"signal.json", PINS["../steering_inquiry/signal.json"])
    graph.verify()
    for line in (PREV/"SHA256SUMS").read_text().splitlines():
        code, name = line.split("  ")
        check(digest(PREV/name) == code, "Predecessor drift "+name)
    check(len(set(TRAIN) | set(DEV) | set(TEST)) == 960, "Overlapping streams")
    for name in ("tape.json", "panels.json"):
        old = read(PREV/name)
        check(SEED >= old["seed"]+96*old["stride"], "Overlapping draws")


def build(s, i, initial, zero, one):
    # The 48 programmed orientations are part of the simulation.
    public = faces(s, i)[0]
    return dict(s=s, i=i, votes=[one[j] if public >> j & 1 else zero[j] for j in range(48)])


def inputs():
    names = ["PROTOCOL.md", "panels.py", "../steering_inquiry/signal.json",
             *("../"+str(p.relative_to(COMPASS)) for p in TEMPLATES)]
    libs = {n: digest(LAB/"CAT_CAS"/"_lib"/("compass_"+n+".py"))
            for n in ("generation", "panels", "beliefs", "replay", "measurements")}
    return dict(seed=SEED, stride=10000, streams=list(TEST), libraries=libs, hashes=source_hashes(HOME, names))


def acquire(write=False):
    verify_inputs()
    batch = generate(TEST, SEED, build)
    check(batch.totals == dict(reads=603979776, packet_bytes=603979776, toggles=0,
                               keys=55392, rows=24576, incorrect=0, ambiguous=0), "Sensor totals")
    seal("records.jsonl", journal(batch.rows()), write)
    seal("tape.json", encode(dict(**inputs(), totals=batch.totals, receipts=batch.digest,
                                  records=digest("records.jsonl"))), write)
    print("Acquired", digest("tape.json"), batch.totals, flush=True)


def rows(streams):
    if streams == TEST:
        info = read("tape.json")
        check(all(info[k] == v for k, v in inputs().items()), "Different panel source")
        name, pin = "records.jsonl", info["records"]
    else:
        name = {TRAIN: "../steering_inquiry/records.jsonl", DEV: "../steering_inquiry/fresh.jsonl"}[streams]
        pin = PINS[name]
    raw = (HOME/name).read_bytes()
    check(sha256(raw).hexdigest() == pin, "Changed panel journal")
    return ordered_rows(raw, ((s, i) for s in streams for i in range(96)))


def public(row):
    if "votes" in row:
        votes = row["votes"]
    else:
        votes = [256-n if row["public"] >> j & 1 else n for j, n in enumerate(row["zero"][:48])]
    words = translations(visible(votes))
    check(len(set(words)) == 96, "Nonseparating chart")
    return words


def candidates(s):
    return sorted(Random(5810000000+s).sample(range(0, 96, 2), 8))


def check_history(s):
    if str(PREV) not in sys.path:
        sys.path.insert(1, str(PREV))
    from two_futures import example_history, tasks, Tables, ALL
    selected = candidates(s)
    history = example_history(selected)
    learner = Tables()
    for i, bad in enumerate(history):
        approvals = ALL
        for col in history[max(i-4, 0):i+1]:
            approvals &= ~col
        missing = learner.update(bad, approvals if i >= 9 else None)
    check(missing == 1 << 8, "More or fewer than two possible tables")
    check(tasks(history, 8, 3) == tuple((h, (0, 0, 0)) for h in selected), "Other possible routes")


def chart(row):
    s, i = row["s"], row["i"]
    order = candidates(s)
    Random(5820000000+100*s+i//3).shuffle(order)
    rng = Random(5830000000+100*s+i)
    words = public(row)
    return tuple(sum(((words[h] >> j) & 1) << n for n, h in enumerate(order)) ^ (255*rng.getrandbits(1))
                 for j in rng.sample(range(16), 16))


def cases(streams, first_only=False):
    data = rows(streams)
    for s in streams:
        check_history(s)
        for t in range(32):
            first = chart(next(data))
            mid, last = next(data), next(data)
            if first_only:
                yield s, t, first
            else:
                yield s, t, first, chart(mid), chart(last)
    check(next(data, None) is None, "Extra panels")
