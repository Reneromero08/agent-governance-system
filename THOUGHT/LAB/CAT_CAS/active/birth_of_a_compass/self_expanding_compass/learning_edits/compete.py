"""Lock blind discoveries from matched readers before generating any follow-up labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
from dataclasses import replace
import numpy as np

from anchor import ROOT, check, checked, hashes, ident, save
from enroll import FOUND, restart, wrap
from edits import LENGTH, walk
from install import stream
from learning_edits.propose import select
from wave_readout import encode

ARMS = ("current", "previous", "neutral", "low_margin", "scratch", "direct", "exact", "relearn")


def direct():
    # Privileged analytic control. The fitter is isolated from this code.
    # A pair splits at zero and merges if its separation exactly closes.
    v = np.zeros(LENGTH, np.int32)
    for k in range(8):
        v[2*k] = 1
        v[2*((k+1)*8+k)+1] = -1
    return v


def inputs(name, world, margin):
    options = None
    if name == "scratch":
        rng = np.random.default_rng(world.seed+15100000)
        bits = (2*rng.integers(0, 2, (3, 256), dtype=np.int32)-1)
        world = replace(world, start=bits)
    if name == "low_margin":
        rng = np.random.default_rng(world.seed+22100000)
        options = np.stack([rng.choice(margin[:48+2*k], 16, replace=False) for k in range(16)])
    return world, options


def run_trial(name, world, votes, margin):
    world, options = inputs(name, world, margin)
    log, tables = walk(world, votes, exact=name == "exact", options=options)
    return dict(log, probe=encode(tables) if log["success"] else None)


def readers(rd, template, rules):
    # Reset procedural learning using current examples only. Expose
    # the fitted symbolic policy directly, even if neural fitting would fail.
    base = rules[0]
    control, history = select(stream(rd, 0, 48, template), stream(rd, 10000, 32, template), base)
    return dict(current=rules[rd], previous=rules[rd-1], neutral=base, low_margin=base,
                scratch=base, direct=direct(), exact=base, relearn=control), history


def run(write, pin):
    ledger = checked("lineage.json", pin)
    rows, files = [], ["lineage.json"]
    for rd in (1, 2, 3):
        source = ledger["runs"][rd-1]["pin"]
        raw = (ROOT/f"edit{rd}.holo").read_bytes()
        obj, rules, template, margin = restart(raw, source)
        votes, comparison = readers(rd, template, rules)
        worlds = stream(rd, 20000, 128, template)
        check(len(set(w.fingerprint() for w in worlds)) == 128, "Repeated challenge")
        candidates = {}
        for name in ARMS:
            logs = [run_trial(name, w, votes[name], margin) for w in worlds]
            candidates[name] = logs
            print("Locked", rd, name, ident(logs)[:16], flush=True)
        data = dict(parent=source, evidence=ident(obj["journal"]),
                    selectors={k: ident(v.tolist()) for k, v in votes.items()},
                    worlds=[w.fingerprint() for w in worlds], reset=comparison, attempts=candidates)
        result = wrap(FOUND, data)
        file = f"probes{rd}.holo"
        files.append(file)
        rows.append(dict(round=rd, parent=source, pin=save(file, result, write), size=len(result)))
    print("Commitments", save("blind.json", dict(hashes=hashes(*files), runs=rows), write))


if __name__ == "__main__":
    import sys
    check(len(sys.argv)==3 and sys.argv[1] in ("record", "check"), "Use mode and pin")
    run(sys.argv[1] == "record", sys.argv[2])
