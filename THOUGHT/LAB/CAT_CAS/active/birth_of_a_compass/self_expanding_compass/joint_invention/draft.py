"""Mutate the native proposal at low-margin addresses in response to residual collisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from random import Random

import numpy as np

from base_joint import LAST, PIN, check, decode, digest, ident, keep, mode, hashes
from wave_readout import (SIGNALS, Aperture, encode, quality, readout, signs, stimulus, torch)

INPUTS = ("base_joint.py", "wave_readout.py", "draft.py", "PROTOCOL.md",
          "../paired_search/generation3.holo", "../paired_search/plastic.py")


def search(initial, rng):
    bits = signs(initial)
    candidates = np.argsort(np.abs(initial.detach().numpy()), kind="stable")
    raw = bits @ SIGNALS.T
    start = best = quality(raw)
    history = []
    for j in range(512):
        if best == [128, 0]:
            break
        index = int(rng.choice(candidates[:min(768, 48+2*j)]))
        a, b = divmod(index, 256)
        changed = raw.copy()
        changed[a] -= 2*bits[a, b]*SIGNALS[:, b]
        score = quality(changed)
        accepted = score > best or (score == best and rng.randrange(3) == 0)
        history.append([index, score, accepted])
        if accepted:
            raw, best = changed, score
            bits[a, b] *= -1
    check((raw == bits @ SIGNALS.T).all(), "Incorrect incremental update")
    edited = np.flatnonzero((bits != signs(initial)).ravel()).tolist()
    return dict(start=start, score=best, attempts=history, flips=edited, tables=ident(encode(bits)))


def counterfactual(limit):
    rng = Random(4966200)
    scores = []
    for _ in range(limit):
        bits = np.array(rng.choices([-1, 1], k=768), dtype=np.int32).reshape(3, 256)
        scores.append(quality(bits @ SIGNALS.T))
    return dict(solves=sum(a == [128, 0] for a in scores), trials=limit,
                scores=ident(scores), best=max(scores))


@torch.no_grad()
def run(write):
    before = hashes(*INPUTS)
    check(before[INPUTS[4]] == PIN, "Wrong previous reader")
    state = decode((LAST/"generation3.holo").read_bytes())["geometry"]["coordinates"]
    net = Aperture.reopen(state["weights"])
    # Every old probe has identical predictions on the new class.
    old = SIGNALS[1:65] @ SIGNALS[65:].T
    check(not old.any(), "Old instrument already has access")
    choices = []
    for bank in range(8):
        initial = readout(net, stimulus(bank))[87:]
        log = search(initial, Random(88300+bank))
        choices.append(log)
        print("Bank", bank, log["start"], log["score"], "updates", len(log["attempts"]),
              "net flips", len(log["flips"]), flush=True)
        if log["score"] == [128, 0]:
            break
    cost = sum(1+len(log["attempts"]) for log in choices)
    result = dict(hashes=before, trigger=True, indistinguishable=ident(old.tolist()),
                  predictions="Resolve every signed mask with three frozen tables and refuse flat",
                  costs=cost, proposals=choices, random=counterfactual(cost))
    check(hashes(*INPUTS) == before, "Changed search")
    print(result["random"], keep("draft.json", result, write))


if __name__ == "__main__":
    run(mode())
