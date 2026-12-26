"""Exploratory paired-stream resampling and disagreements between the live model and archive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sensitivity.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
import json

import numpy as np

from timing import HOME, seal, source_hashes
from acquire import encode, require

SEED, TRIALS = 3500000000, 20000
WORLDS = ("novel", "third")


def conflicts(data):
    actions = list(map(json.loads, (HOME / "actions.jsonl").read_bytes().splitlines()))
    width = len(data["policies"])
    counts = {}
    for k, p in enumerate(data["policies"]):
        c = Counter()
        for idx, s in enumerate(data["streams"]):
            for arm, target in enumerate((s["b"] ^ 2, s["third"]), 1):
                for i in range(s["fork"], 96):
                    state = actions[80*idx+i-16][width*arm+k]
                    if state[2] < 5:
                        continue
                    c.update(dict(uses=1, first_five=int(i < s["fork"]+5),
                                  replacement_at80=int(state[4] == target),
                                  other_at80=int(state[4] >= 0 and state[4] != state[1])))
        require(c["uses"] == sum(data["summary"][w][p]["uses"] for w in WORLDS), "Wrong cohort")
        counts[p] = c
    return counts


def sensitivity(write=False):
    data = json.loads((HOME / "results.json").read_bytes())
    seq = data["streams"]
    draw = np.random.default_rng(SEED).integers(len(seq), size=(TRIALS, len(seq)))
    # Sample an entire stream with both replacements, all panels and all methods together.
    def totals(p, field):
        return [sum(s["scores"][w][p][field] for w in WORLDS) for s in seq]
    size = np.array(totals("uniform", "n"))
    denom = size[draw].sum(axis=1)
    comparisons = {}
    for p in ("switch", "fitted", "fallback"):
        for q in data["policies"]:
            if p == q:
                continue
            estimates = {}
            for field, scale in (("loss", 16*data["scale"]), ("uses", 1)):
                diff = np.array([(x-y)/scale for x, y in zip(totals(p, field), totals(q, field), strict=True)])
                ratios = diff[draw].sum(axis=1)/denom
                lo, hi = np.quantile(ratios, [.025, .975]).tolist()
                estimates[field] = dict(change=float(diff.sum()/size.sum()), lower=lo, upper=hi,
                                        wins=int((diff < 0).sum()), losses=int((diff > 0).sum()))
            comparisons[p+"_minus_"+q] = estimates
    result = dict(status="exploratory", streams=len(seq), trials=TRIALS, seed=SEED,
                  conflicts=conflicts(data), paired=comparisons,
                  hashes=source_hashes(HOME, ("sensitivity.py", "actions.jsonl", "results.json")))
    seal(HOME / "sensitivity.json", encode(result), write)
    for k in ("switch_minus_challenge", "switch_minus_wait", "switch_minus_fallback",
              "fitted_minus_switch", "fitted_minus_fallback"):
        print(k, comparisons[k])
    print(result["conflicts"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    sensitivity(parser.parse_args().write)
