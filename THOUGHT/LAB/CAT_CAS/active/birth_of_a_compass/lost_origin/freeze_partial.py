"""Record decisions on fresh paths before evaluating the three candidate explanations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
import numpy as np

from origin_source import (BUDGET, COMPASS, HOME, PANEL, check, digest, journal, read, seal,
                           source_hashes, verify)
from observer_origin import diagnose
from partial_observer import observe
from trials_origin import diagnostic, labels, paid

FROZEN = {
    "PARTIAL.md": "f44acd0c6f853d194b0cfc1970f7193774301bee7e8649b4fac30cf2cd3f2041",
    "scores.json": "db409836789d6a87d1015db653f74ce53dd45cccdae73eb882a4ec0776c21338",
}


def trials(panel, slot):
    data = diagnostic(panel, slot, 12)
    shuffle = np.random.default_rng([792365, panel, slot, 12])
    mixed = data["R"].copy()
    for k in range(BUDGET//12):
        # Shuffle all repeat blocks together before they reach the
        # observer. This permutes the thresholded marks identically.
        mixed[k, 1] = mixed[k, 1, shuffle.permutation(11)]
    data["perm"] = mixed
    return [data[name] for name in labels(panel, slot)[1]]


def predictions():
    for p in range(PANEL, 2*PANEL):
        for s in range(44):
            paths = []
            for k, data in enumerate(trials(p, s)):
                seed = (p, s, 12, k)
                new = observe(paid(data, seed))
                old = diagnose(paid(data, seed), 12, 3, True)
                paths.append(dict(two=old, three=new))
            yield dict(panel=p, slot=s, paths=paths)


def lock(write=False):
    g = verify()
    check(source_hashes(HOME, FROZEN) == FROZEN, "Partial protocol or results changed")
    g.record(COMPASS/HOME.name/"scores.json", FROZEN["scores.json"])
    g.verify()
    cfg = read("design.json")["detected"]["shape"]
    check((cfg["r"], cfg["t"]) == (12, 3), "Sensor")
    raw = b"".join(journal(x) for x in predictions())
    seal("new_paths.jsonl", raw, write)
    inputs = [*FROZEN, "partial_observer.py", "freeze_partial.py", "new_paths.jsonl"]
    record = dict(hashes=source_hashes(HOME, inputs), paths=3*PANEL*44)
    seal("partial_lock.json", record, write)
    print("Fresh panel lock", digest("partial_lock.json"), flush=True)
    return record
