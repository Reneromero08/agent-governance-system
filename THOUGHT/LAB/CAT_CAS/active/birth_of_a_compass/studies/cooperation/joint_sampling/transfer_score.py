"""Compare the local controller with the same sweep, paid history and decision tree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
import numpy as np

from outcomes import profitable
from source import HOME, REPS, POPULATIONS, TWINS, check, digest, encode, lines, read, seal, source_hashes
from transfer import ARMS

PIN = "eab18a71f6299b857ffb20e28f5402ce23a3b6391410087bf8f48d96a27cfd68"
SEED = 6500000000


def describe(records):
    summary = {}
    for name, row in zip(ARMS, records.sum(axis=0).tolist(), strict=True):
        right, wrong, withheld, cost, panels, flagged, tested, used, silent, score = row
        n = right+wrong+withheld
        summary[name] = dict(right=right, wrong=wrong, defer=withheld, cost=cost, n=n, mean=cost/n,
                             panels=panels, warnings=flagged, actions=tested, calibrated_uses=used,
                             silent=silent, net=score/(160*n))
    return summary


def compare(rows):
    blocks = rows.reshape(REPS, 70, len(ARMS), 10).sum(axis=1)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(REPS, size=(10000, REPS))
    paired = {}
    for i, name in enumerate(ARMS[1:], 1):
        values = {}
        for k, label, scaling in ((9, "score", 160), (3, "packets", 1), (0, "coverage", 1)):
            diff = blocks[:, 0, k]-blocks[:, i, k]
            norm = len(rows)*scaling
            values[label] = dict(mean=float(diff.sum()/norm),
                                 interval=np.quantile(diff[idx].sum(axis=1)/norm, [.025, .975]).tolist())
        paired[name] = values
    return paired


def report(write=False):
    check(digest("transfer.json") == PIN and read("transfer.json")["hashes"]["transfer.jsonl"] ==
          digest("transfer.jsonl"), "Different instrument")
    data, samples, examples = [], [], {}
    for i, (idx, *log) in enumerate(lines("transfer.jsonl")):
        check(i == idx, "Missing transfer")
        support = POPULATIONS[i % 70]
        positive = profitable(support)
        samples.append(support)
        group = []
        for answer, cost, n, alarms, actions, calibrated, _ in log:
            right, wrong = int(answer == positive), int(answer is not None and answer != positive)
            group.append([right, wrong, int(answer is None), cost, n, int(alarms > 0), actions, calibrated,
                          int(not alarms and wrong), 160*(right-9*wrong)-cost])
        if group[0][0] and group[3][1]:
            examples.setdefault("recovered", i)
        if group[0][0] and group[1][2]:
            examples.setdefault("cheaper", i)
        if group[-1][8]:
            examples.setdefault("broken", i)
        data.append(group)
    rows = np.asarray(data, dtype=np.int64)
    check(rows.shape == (4480, len(ARMS), 10), "Wrong split")
    whole = describe(rows)
    groups = {name: describe(rows[[f(w) for w in samples]]) for name, f in {
        "upgrade": profitable, "retain": lambda s: not profitable(s),
        "even": lambda s: s == TWINS[0], "odd": lambda s: s == TWINS[1]}.items()}
    pairs = compare(rows)
    costs = rows[:, 0, 3]-rows[:, 1, 3]
    passed = not whole["local"]["wrong"] and groups["upgrade"]["local"]["right"] >= 288 and (
        pairs["early"]["score"]["interval"][0] > 0)
    hashes = source_hashes(HOME, ["transfer_score.py", "transfer.json", "outcomes.py"])
    record = dict(hashes=hashes, seed=SEED, all=whole, by_group=groups, paired=pairs,
                  examples=examples, cost_vs_early=dict(less=int(sum(costs < 0)), more=int(sum(costs > 0)),
                  same=int(sum(costs == 0))), passed=passed)
    seal("local_results.json", encode(record), write)
    print("Local", passed, digest("local_results.json"))
    return record
