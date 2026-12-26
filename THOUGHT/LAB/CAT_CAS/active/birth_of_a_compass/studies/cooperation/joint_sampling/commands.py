"""Generate paired instruments and sell only the requested trial outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from itertools import permutations

import numpy as np

from experiment import interact
from search import investigate
from source import (HOME, PERMS, POPULATIONS, REPS, borrow, check, digest, encode, journal,
                    library, read, seal, source_hashes, verify)

SEED = 6200000000
ARMS = ("learn", "early", "sweep", "given", "unsafe", "guard", "independent")
PINS = {"REPLAY.md": "f447a83e9ee16b4660a313613e08cf658887e72f1a3a14c4815b50740b1c4daf",
        "audit.json": "3de0b2b3e49dc05ff65c1678fede2ad44cd8b2e6a4f98f99d0ef4ec374ea3168"}


def transforms():
    group = []
    for a, b, c in permutations(range(1, 8), 3):
        if a ^ b != c:
            group.append((0, a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c))
    check(len(set(group)) == 168, "Wrong chart group")
    return group


def transform_losses(loss, chart, start):
    return sum(1 << cmd for cmd in range(8) if loss >> (start ^ chart[cmd]) & 1)


def bank():
    rng = np.random.default_rng(SEED)
    count = REPS*len(POPULATIONS)
    draws = rng.integers(8, size=(count, 72, 16), dtype=np.uint8)
    wiring = rng.integers(168, size=(count, 72, 1), dtype=np.uint8)
    names = rng.integers(6, size=(count, 72, 1), dtype=np.uint8)
    data, receipt = borrow(np.concatenate((draws, wiring, names), axis=2), SEED+1)
    return data, receipt


def instruments(data):
    group = transforms()
    losses = [x for _, x in library()]
    converted = [[[transform_losses(mask, chart, base) for base in range(8)]
                  for chart in group] for mask in range(256) if mask in {m for v in losses for m in v}]
    keys = sorted(set(m for v in losses for m in v))
    indexed = dict(zip(keys, converted, strict=True))
    for j, trial in enumerate(data):
        support = POPULATIONS[j % 70]
        name = PERMS[int(trial[0, 17])]
        fixed = int(trial[0, 16])
        chart = group[fixed]
        prior = tuple(sorted((chart.index(3), chart.index(7))))
        stable, drifting, separate = [], [], []
        for row in trial.tolist():
            x = support[row[0] & 3]
            masks = [losses[x][i] for i in name]
            stable.append([indexed[m][fixed][row[1+i]] for i, m in enumerate(masks)])
            drifting.append([indexed[m][row[16]][row[1+i]] for i, m in enumerate(masks)])
            separate.append(sum(1 << i for i, m in enumerate(masks)
                                if any(m >> p & 1 for p in row[4+4*i:8+4*i])))
        yield j, stable, drifting, prior, separate


def assay(arm, instrument, known=()):
    trace = bytearray()
    used = {}
    def query(panel, i, commands):
        check(len(trace) < 3*72 and i in range(3) and len(commands) == len(set(commands)) == 4,
              "Invalid purchase")
        check(all(x in range(8) for x in commands), "Illegal command")
        chosen = sum(1 << x for x in commands)
        before = used.get((panel, i), 0)
        check(not before & chosen, "Repeated path")
        used[panel, i] = before | chosen
        hits = chosen & instrument[panel][i]
        trace.extend((i, chosen, hits))
        return [x for x in commands if hits >> x & 1]
    summary = investigate(arm, query, known)
    check(len(trace) == 3*summary["cost"], "Cost mismatch")
    return dict(**summary, trace=trace.hex())


def run(write=False):
    verify()
    check(source_hashes(HOME, PINS) == PINS, "Changed replay plan")
    data, receipt = bank()
    def log():
        for j, stable, drifting, prior, separate in instruments(data):
            records = {}
            for arm in ARMS[:-1]:
                board = drifting if arm in ("unsafe", "guard") else stable
                records[arm] = assay(arm, board, prior if arm == "given" else ())
            records["independent"] = interact("choose", separate)
            yield dict(index=j, records=records)
    seal("commands.jsonl", journal(log()), write)
    hashes = source_hashes(HOME, [*PINS, "commands.py", "commands.jsonl", "search.py",
                                 "buyer.py", "source.py", "experiment.py"])
    record = dict(hashes=hashes, receipt=receipt, seed=SEED, reps=REPS, variants=ARMS)
    seal("responses.json", encode(record), write)
    print("Purchased outcomes", digest("responses.json"), flush=True)
