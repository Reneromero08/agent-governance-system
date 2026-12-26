"""Measure the deadline comparison and remove genuinely ambiguous evidence from fixed histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from collections import Counter

import numpy as np

from audit_trials import (EVERY, NEG, POPS, POS, WITH, constrain, family, mixed, space)
from deadline_trials import ARMS, BOOTSTRAP, SEEDS
from possibilities import HOME, check, digest, encode, lines, read, seal, source_hashes

PIN = "03796ecf36e509d4c500b8ffcee84ebacad015cca6d09380eb10ab70ca964aa2"


def without(faces, removed):
    r = EVERY
    for j, face in enumerate(faces):
        if j not in removed:
            r &= family(face)
    return r


def profile_set(r):
    idx = (r & -r).bit_length()-1
    return sorted(POPS[idx])


def ablate(j, group, arm, tally, examples):
    answer, _, _, n, raw = group[ARMS.index(arm)]
    faces = []
    for tag, outcome in zip(*[iter(bytes.fromhex(raw))]*2, strict=True):
        if tag & 8:
            faces.append(255)
        faces[-1] = constrain(faces[-1], tag%8//2, tag%2, outcome.bit_count())
    check(n == len(faces), "Bad reset")
    r = EVERY
    uses = []
    for t, f in enumerate(faces[:-1]):
        s = r & family(f)
        if s in space()[1]:
            different = {r & h for x, h in enumerate(WITH) if f >> x & 1 and r & h}
            if r != s and s not in space()[0] and len(different) > 1:
                uses.append(t)
                tally["updates"] += 1
            r = s
    if not uses:
        return
    tally["retained"] += 1
    if answer is None:
        return
    tally["retained_then_answered"] += 1
    alternate = without(faces, uses)
    if not mixed(alternate):
        return
    tally["necessary"] += 1
    solo = [t for t in uses if mixed(without(faces, {t}))]
    tally["one_removal_suffices"] += int(bool(solo))
    examples.append(dict(run=j, faces=faces, removed=uses, alone=solo, answer=answer,
                         yes=profile_set(alternate & POS), no=profile_set(alternate & NEG),
                         paired={name: v[:4] for name, v in zip(ARMS, group, strict=True)}))


def contrast(data, arms, draw):
    blocks = data.reshape(128, 70, len(ARMS), -1).sum(axis=1)
    source, target = [ARMS.index(x) for x in arms]
    diffs = blocks[:, source]-blocks[:, target]
    result = {}
    for col, name, scale in ((0, "coverage", 70), (2, "useful_recall", 5), (3, "attempts", 70),
                             (4, "protected", 70), (5, "score", 70*640)):
        means = diffs[draw, col].mean(axis=1)/scale
        result[name] = [float(diffs[:, col].mean()/scale), *np.quantile(means, [.025, .975]).tolist()]
    delta = data[:, source, 0]-data[:, target, 0]
    result["wins_ties_losses"] = [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())]
    return result


def assess(law):
    rows = []
    removed = {key: Counter() for key in ("one", "one13")}
    examples = {key: [] for key in removed}
    for j, (idx, *group) in enumerate(lines("fresh_"+law+".jsonl")):
        check(idx == j, "Missing entry")
        for key in removed:
            ablate(j, group, key, removed[key], examples[key])
        truth = {1, 2, 4} <= POPS[j%70]
        batch = []
        for ans, cost, protected, _, _ in group:
            right = int(ans == truth)
            wrong = int(ans is not None and not right)
            batch.append([right, wrong, int(right and truth), cost, protected, 640*(right-9*wrong)-cost-7*protected])
        rows.append(batch)
    data = np.asarray(rows, dtype=np.int64)
    check(data.shape == (8960, len(ARMS), 6), "Different data")
    summary = {}
    for arm, record in zip(ARMS, data.sum(axis=0).tolist(), strict=True):
        right, wrong, useful, cost, locks, net = record
        summary[arm] = dict(right=right, wrong=wrong, useful=useful, deferred=8960-right-wrong,
                            attempts=cost/8960, protected=locks/8960, score=net/(640*8960))
    draw = np.random.default_rng(BOOTSTRAP[law]).integers(128, size=(10000, 128))
    pairs = [("one", k) for k in ARMS[1:]]+[("one13", "zero13"), ("zero", "adaptive")]
    deltas = {a+"-"+b: contrast(data, (a, b), draw) for a, b in pairs}
    passed = (not summary["one"]["wrong"] and summary["one"]["useful"] >= 576
              and deltas["one-adaptive"]["coverage"][1] > 0)
    memory = removed["one"]["retained"] > 0 and deltas["one-zero"]["coverage"][1] > 0
    return dict(summary=summary, pairs=deltas, passed=passed, memory_gain=memory,
                removal=removed, examples=examples, seed=BOOTSTRAP[law])


def report(write=False):
    check(digest("evidence.json") == PIN, "Different audit")
    record = {k: assess(k) for k in SEEDS}
    hashes = source_hashes(HOME, ["ablation.py", "evidence.json"])
    seal("deadline.json", encode(dict(hashes=hashes, results=record)), write)
    print("Deadline and memory", {k: [v["passed"], v["memory_gain"]] for k, v in record.items()})
    return record
