"""Fit a question selector using only purchased training evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B train.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from hashlib import sha256
import json

from arena import (HERE, LEARN, WARM, buyer, encode, journal, panels, private, require,
                   seal, sources, view, warm_site)
from beliefs import BASE, mix, predict, translations, update, vote
from policy import UNIT, certainty, fit, reward

LOG, FIT = HERE / "training.jsonl", HERE / "fit.json"


def learn(write=False):
    hashes = sources()
    blocks, receipt = panels(True)
    records, examples = [], []
    for offset, s in enumerate(LEARN):
        w = BASE
        skip = None
        for row in blocks[s]:
            i = row["i"]
            rules = translations(view(row))
            buy = buyer(row, row["truth"][offset % 4])
            if i < WARM:
                ask = warm_site(s, i)
                n = buy(ask)
                w = update(w, rules, ask, vote(n))
                row["bought"] = [ask, n]
            else:
                coin, q = private(s, i)
                audit = int(coin < UNIT//2)
                before = mix(w)
                prior = predict(before, rules)
                ask = q if audit else prior.dispute()
                n = buy(ask)
                y = vote(n)
                improvement = None
                if audit and skip is not None:
                    other = predict(mix(skip), rules)
                    improvement = reward(other, prior, ask, y)
                    examples[-1][2] = improvement
                p = certainty(before)
                examples.append([p, audit, None])
                row["bought"] = [ask, n, p, audit, improvement]
                skip, w = w, update(before, rules, ask, y)
            records.append(row)
    model = fit(examples)
    raw = journal(records)
    data = dict(hashes=hashes, log=sha256(raw).hexdigest(), restoration=receipt, model=model)
    require(hashes == sources(), "Sources changed during training")
    seal(LOG, raw, write)
    seal(FIT, encode(data), write)
    print("Training", {k: v for k, v in model.items() if k not in ("bins", "candidates")},
          "model", sha256(encode(data)).hexdigest(), flush=True)
    return data


def frozen():
    data = json.loads(FIT.read_bytes())
    require(data["hashes"] == sources() and data["log"] == sha256(LOG.read_bytes()).hexdigest(),
            "Training evidence differs")
    return data["model"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    learn(parser.parse_args().write)
