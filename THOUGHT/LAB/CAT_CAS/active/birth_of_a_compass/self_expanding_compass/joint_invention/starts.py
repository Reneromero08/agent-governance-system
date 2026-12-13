"""Retrospective check of the local search on independent random tables and untrained cores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from random import Random

from base_joint import LAST, check, decode, hashes, ident, keep, load, mode
from draft import search
from wave_readout import Aperture, readout, stimulus, torch

SCORED = "7edc063b9d9d68287d7288b39a3fa21b3cd3037edfe18c11ff479d1f3ec6fb1c"


def summarize(logs):
    steps = [1+len(v["attempts"]) if v["score"][0] == 128 else None for v in logs]
    return dict(n=len(steps), costs=steps, pass_by={str(n): sum(t is not None and t <= n for t in steps)
                for n in (1, 8, 16, 32, 54, 128, 256, 513)}, logs=ident(logs))


@torch.no_grad()
def run(write):
    load("scores.json", SCORED)
    prior = decode((LAST/"generation3.holo").read_bytes())["geometry"]["coordinates"]
    net = Aperture.reopen(prior["weights"])
    records = {"signs": [], "untrained": [], "inherited": []}
    for j in range(256):
        rng = Random(9002100+j)
        arbitrary = torch.tensor([rng.uniform(-1, 1) for _ in range(768)], dtype=torch.double)
        records["signs"].append(search(arbitrary, Random(88300+j)))
        if j < 64:
            torch.manual_seed(9102100+j)
            untrained = Aperture().eval()
            logits = readout(untrained, stimulus(j%8))[87:]
            records["untrained"].append(search(logits, Random(88300+j)))
        if j < 8:
            logits = readout(net, stimulus(j))[87:]
            records["inherited"].append(search(logits, Random(88300+j)))
    result = {k: summarize(v) for k, v in records.items()}
    check(result["inherited"]["costs"][0] == 54, "Original search not reproduced")
    for k, v in result.items():
        print(k, v["n"], v["pass_by"])
    print(keep("starts.json", dict(hashes=hashes("starts.py", "scores.json"), baselines=result), write))


if __name__ == "__main__":
    run(mode())
