"""Measure the prospective bank and seal choices using only past and present evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from hashlib import sha256
import json

from branching import (HOME, EMPTY, State, Store, advance, digest, encode, frozen_policy, journal,
                       library, menu, plan, read, require, seal, source_hashes, ALL)
from imagine import PINS, choose, old_futures
from bank import model
from acquire import COMPASS, TEMPLATES, generate, mapped_row, schedule
from ranking import visible
from CAT_CAS._lib.compass_beliefs import vote, visible as decode
from CAT_CAS._lib.compass_replay import buyer, ordered_rows

POLICY = "4ef9a82a2fe8f45eb0712b4cc12c20d58a8b8e28767e692a09f648ec3c9bb62f"
IDS = range(2300, 2396)
T = (3, 7, 9)
SEED = 4200000000
RAW = HOME/"probe_records.jsonl"


def inputs():
    require(digest(HOME/"imagine.py") == POLICY and source_hashes(HOME, PINS) == PINS,
            "Changed chooser")
    fit = model()
    return dict(libraries=fit["libraries"], seed=SEED, stride=10000, ids=list(IDS))


def acquire(write=False):
    info = inputs()
    bank = generate(IDS, SEED, mapped_row)
    require(bank.totals == dict(incorrect=0, ambiguous=0, reads=301989888, packet_bytes=301989888,
                                toggles=0, rows=24576, keys=27744), "Probe audit")
    seal(RAW, journal(bank.rows()), write)
    names = ["future_bank.py", "imagine.py", RAW.name, *PINS,
             *("../"+str(p.relative_to(COMPASS)) for p in TEMPLATES)]
    receipt = dict(**info, totals=bank.totals, receipts=bank.digest, hashes=source_hashes(HOME, names))
    seal(HOME/"probe_bank.json", encode(receipt), write)
    print("Prospective bank restored", digest(RAW), bank.totals, flush=True)


def blocks():
    bank = read("probe_bank.json")
    require(all(bank[k] == v for k, v in inputs().items()) and
            bank["hashes"] == source_hashes(HOME, bank["hashes"]), "Changed prospective bank")
    rows = ordered_rows(RAW.read_bytes(), ((s, i) for s in IDS for i in range(96)))
    for s in IDS:
        yield s, [next(rows) for _ in range(96)]
    require(next(rows, None) is None, "Trailing row")


def pilot(panels, past, fit, table):
    warm = library.BASE
    for i in range(16):
        _, q, rules, pay = next(panels)
        warm = rules.update(warm, q, pay(False))
    ref = library.reference(warm)
    state = State(library.initialize("partial", warm), EMPTY, Store(), ())
    base = None
    proposals = []
    for i in range(16, 89):
        x, q, rules, pay = next(panels)
        work = plan(state, rules, x, q, ref)
        f = work[0]
        if base is None and i >= 56 and f.run == 0 and len(state.evidence) == 5:
            base = i
        if base is None and i == 81:
            return None, None
        if base is not None:
            r = i-base
            if f.run != r:
                return f.h, None
            for t in T:
                d = t-r
                if d in (2, 3):
                    mask = ALL ^ (1 << f.h)
                    for old in state.evidence:
                        mask &= old
                    view = visible(dict(d=d, **menu(rules, ref, f, q, mask)))
                    picks = choose(view, f.h, state.evidence, x, past, fit)
                    proposals.append(dict(t=t, i=i, d=d, **picks))
            if r == 7:
                return f.h, proposals
        state = advance(state, work, rules, x, ref, q, pay(base is not None), table)
    raise ValueError("Missing pivot")


def prepare(rows, spec, log):
    for i, row in enumerate(rows):
        x = decode([256-v if row["public"] >> j & 1 else v for j, v in enumerate(row["zero"][:48])])
        q = row["q"]
        require(x == row["public"], "Public measurement failure")
        def pay(returned):
            face = row["truth"][int(not returned and i >= spec["gap"])]
            y = vote(buyer(row["zero"], face)(q))
            require(y in (0, 1) and len(log) == i, "Invalid charge")
            log.append([x, q, y])
            return y
        yield x, q, library.Rules(x), pay


def choices(write=False):
    past, fit, table = old_futures(), model(), frozen_policy()
    locked, excluded = [], {}
    for s, rows in blocks():
        spec, log = schedule(s), []
        memory, plans = pilot(prepare(rows, spec, log), past, fit, table)
        if memory is None or memory != spec["b"]:
            excluded[str(s)] = "no_reset" if memory is None else "wrong_storage"
            plans = []
        else:
            require(len(plans) == 6 and all(v["b"] == memory for v in plans), "Inconsistent checkpoint")
        locked.append(dict(s=s, preparation=log, choices=plans))
    seal(HOME/"probe_choices.jsonl", journal(locked), write)
    info = dict(streams=len(IDS)-len(excluded), excluded=excluded, futures=len(past),
                hashes=source_hashes(HOME, ["probe_bank.json", "probe_choices.jsonl"]))
    seal(HOME/"probe_lock.json", encode(info), write)
    print("Locked", info, flush=True)
    return locked
