"""Measure a disjoint follow-up bank after freezing the causal policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from bank import (HOME, digest, encode, generate, journal, mapped_row, ordered_rows, read, receipt,
                  seal, source_hashes)
from learner import check

IDS = range(3400, 3784)
SEED = 5400000000
PINS = {
    "COVER.md": "76b184c1c19e375b7b240e98460d4ebe8573edd6fbd1242950531355292536b1",
    "cover.py": "8dfca8199584beed9f2d0a766450c37b4c715016120f9acfa647e3c411b9fc08",
    "results.json": "6d7bbc5a1256b4df2f7fe99e13e80b0d746cd5ae169d1ad4b4a30e132a64fce9",
    "Paths.lean": "1fd3359342ef463a6c73679a1ae5b12d0bbb18a2f813b4f5a344f6b212f40925",
}


def inputs():
    check(source_hashes(HOME, PINS) == PINS, "Altered follow-up")
    a = receipt()
    b = read("tape.json")
    check(all(b[k] == v for k, v in a.items()), "Altered acquisition")
    check(set(IDS).isdisjoint(a["streams"]) and SEED >= a["seed"]+96*a["stride"], "Overlapping banks")
    return dict(seed=SEED, stride=10000, streams=list(IDS))


def acquire(write=False):
    meta = inputs()
    batch = generate(IDS, SEED, mapped_row)
    check(batch.totals == read("tape.json")["totals"], "Unexpected totals")
    seal("fresh.jsonl", journal(batch.rows()), write)
    hashes = source_hashes(HOME, [*PINS, "fresh.py", "fresh.jsonl"])
    seal("panels.json", encode(dict(hashes=hashes, **meta, totals=batch.totals, receipts=batch.digest)), write)
    print("Fresh panels", digest("panels.json"), batch.totals, flush=True)


def blocks():
    info = read("panels.json")
    check(all(info[k] == v for k, v in inputs().items()) and
          source_hashes(HOME, info["hashes"]) == info["hashes"], "Changed second bank")
    rows = ordered_rows((HOME/"fresh.jsonl").read_bytes(), ((s, i) for s in IDS for i in range(96)))
    for s in IDS:
        yield s, [next(rows) for _ in range(96)]
    check(next(rows, None) is None, "Extra record")
