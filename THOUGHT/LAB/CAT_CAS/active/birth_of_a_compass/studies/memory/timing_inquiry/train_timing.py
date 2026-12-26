"""Fit a threshold on old observations with a held-out uniform-site scoring rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B train_timing.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json

from timing import DEN, HOME, PREV, journal, rollout, seal, source_hashes
from sensors import observations
from acquire import encode, records, require

FILE = HOME / "training.json"
PINS = {
    "PROTOCOL.md": "b3e23f4d9f5e0bcd9d92c08d34180d8e15c6c1e265cdc9937dae77d591511883",
    "../challenge_memory/results.json": "97767af5c54296dcd990bacdbd4873418da6027f3217da655ef13056d214400c",
    "../challenge_memory/records.jsonl": "3eb28b9e0e9ee182c6685e235fd464a811caf99f0cb16b060745a08aeb66f1f7",
    "../challenge_memory/observations.jsonl": "3be9537ab32e6ee07e0ec83dc2ba9accd3588cb18901ce15a97709386bfc3a29",
    "../challenge_memory/acquire.py": "89315cb6bdaf2c37c08069592e65a5f6667e697e487538154008574a0881f42e",
    "../challenge_memory/questions.py": "f0266015d9707840bd15d82e6c3f14b2dc5d2dab0a3b6ba08e36e4fc0c83ebc4",
}


def pins():
    require(source_hashes(HOME, PINS) == PINS, "Parent or protocol changed")
    return source_hashes(HOME, [*PINS, "timing.py", "sensors.py", "train_timing.py",
                                "../challenge_memory/tape.json", "../rule_recall/slot.py",
                                "../adaptive_memory/policy.json", "../adaptive_memory/retention.py",
                                "../online_map/shrinkage.py"])


def select(scores, field):
    return min(range(7), key=lambda t: (scores[t][field], -t))


def score(batches, archived):
    # The fitter receives only issued probabilities and old uniform labels.
    costs, key = [Counter() for _ in range(7)], sha256()
    for i, (_, q, pairs) in enumerate(archived):
        if i % 96 < 16:
            continue
        batch = next(batches)
        key.update(journal([[d.site, d.state[2], d.forecast[q]] for d in batch]))
        for idx, decision in enumerate(batch):
            arm, t = divmod(idx, 7)
            j, y = pairs[4*arm]
            require(j == q and y in (0, 1), "Different scoring site")
            run = decision.state[2]
            loss = (decision.forecast[q]-DEN*y)**2
            costs[t].update(dict(n=1, plain=loss, weighted=loss*(1+int(run >= 5)),
                                 standby=int(run >= 0), challenge=int(min(run, 5) >= t),
                                 active=int(run >= 5), misses=int(run >= 5 and loss > 0)))
    require(next(batches, None) is None and all(c["n"] == 20480 for c in costs), "Training length")
    return costs, key.hexdigest()


def train(write=False):
    hashes = pins()
    archived = map(json.loads, (PREV / "observations.jsonl").read_bytes().splitlines())
    traces = rollout(range(7), observations(records(), 7))
    costs, commitment = score(traces, archived)
    result = dict(hashes=hashes, registration="20453f6c", scale=DEN**2,
                  totals=costs, commitment=commitment, threshold=select(costs, "weighted"),
                  unweighted=select(costs, "plain"), coin=[costs[4]["challenge"], costs[4]["standby"]])
    seal(FILE, encode(result), write)
    print("Training optimum and unweighted optimum", result["threshold"], result["unweighted"],
          "coin", result["coin"], flush=True)
    for t, row in enumerate(costs):
        print(t, row["weighted"]/(DEN**2*row["n"]), row["plain"]/(DEN**2*row["n"]), row["misses"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    train(parser.parse_args().write)
