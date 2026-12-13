"""Require the original trace, a repeatable practice gain and a live proof before sealing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from origin import (PARENT, PARENT_PIN, PREDICTIONS, SURVEYS, check, decode, development,
                    digest, ident, mode, pins, retain, worker)
from succession import RUNTIME, promote, reopen, source

INPUTS = ("PROTOCOL.md", "reflect.py", "evolve.py", *RUNTIME, "../discovery/learn.py",
          "../discovery/aperture.holo", "../discovery/learned.holo", "../discovery/proposals.json",
          "../../relearn.py")


def run(write):
    before = pins(*INPUTS)
    views = development()
    parent = (PARENT/"aperture.holo").read_bytes()
    old = (PARENT/"proposals.json").read_bytes()
    check(digest(parent) == PARENT_PIN and digest(old) == PREDICTIONS and
          before["../discovery/learned.holo"] == SURVEYS, "Wrong parent")
    monitoring = decode(old)
    check(monitoring["view"] == ident(views), "Replayed another calibration")
    result = worker("reflect.py", dict(parent=parent.decode("ascii"), surveys=views))
    obs = result["observation"]
    check(result["inputs"] == monitoring["view"] and
          obs["published"] == monitoring["restart"]["cold"], "Different initial reader")
    trace = retain("training.json", dict(result, hashes=before), write)
    print("Detection", obs["faults"], "clean fits", result["quiet"]["trained"], flush=True)
    check(result["trained"], "No failure requiring a new rule")
    print("Practice", len(result["practice"]), "of", result["available"], "pairs", trace)
    for r in result["runs"]:
        print("Seed", *(r[k] for k in ("seed", "initial", "best", "program", "epoch",
                                       "null", "uniform", "erased")))
    print("Short grammar", result["context_free"], flush=True)
    packet = promote(parent, result, trace)
    pattern, program = reopen(packet, digest(packet))
    best = result["selected"]
    check(pattern == result["pattern"] and program == best["program"], "Broken lineage")
    check(before == pins(*INPUTS), "Changed during training")
    proof = retain("Emitted.lean", source(program).encode(), write)
    pin = retain("successor.holo", packet, write)
    receipt = dict(parent=PARENT_PIN, pattern=pattern, program=program, proof=proof,
                   inputs=ident(views), hashes=pins("successor.holo", "Emitted.lean", "training.json"))
    print("Sealed", pin, retain("admission.json", receipt, write), flush=True)
    return receipt


if __name__ == "__main__":
    run(mode())
