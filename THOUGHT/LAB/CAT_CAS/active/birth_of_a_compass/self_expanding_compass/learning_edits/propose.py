"""Grow a sparse signed edit program from measured effects and select by deployment success.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import numpy as np

from anchor import check, ident
from edits import LENGTH, fitness, walk


def simplify(observations, inherited):
    # Learn the change in the number of tied pairs. No proposed
    # formula or optimal edit label enters this step.
    x = np.stack([a for a, _ in observations]).astype(np.int64)
    y = np.array([b for _, b in observations], dtype=np.int64)
    votes = inherited.copy()
    residual = y-x @ votes
    power = (x*x).sum(axis=0)
    trace = []
    path = []
    for _ in range(32):
        corr = x.T @ residual
        # Consider one increment or decrement to each term. The best
        # permitted decrease in squared error wins. Stop on no gain.
        gain = np.concatenate((2*corr-power, -2*corr-power))
        gain[np.concatenate((votes == 1, votes == -1))] = -1
        choice = int(gain.argmax())
        if gain[choice] <= 0:
            break
        index = choice % LENGTH
        change = 1 if choice < LENGTH else -1
        votes[index] += change
        residual -= change*x[:, index]
        trace.append([index, change, int(residual @ residual)])
        path.append(votes.copy())
    evidence = dict(examples=len(y), before=int((y-x@inherited)@(y-x@inherited)),
                    after=int(residual@residual), updates=trace, support=int((power > 0).sum()),
                    fingerprint=ident([x.tolist(), y.tolist()]))
    return path, evidence


def summarize(logs):
    return dict(grade=fitness(logs), trials=sum(x["trials"] for x in logs),
                terms=sum(x["terms"] for x in logs), trace=ident(logs))


def diagnose(examples, parent):
    feedback, logs = [], []
    for task in examples:
        logs.append(walk(task, parent, feedback)[0])
    first = next((i for i, rec in enumerate(logs) if not rec["success"]), None)
    witness = None if first is None else dict(installation=examples[first].fingerprint(),
                                               seed=examples[first].seed, failure=logs[first])
    return feedback, witness, summarize(logs)


def select(train, valid, inherited):
    observations, witness, initial = diagnose(train, inherited)
    result = dict(diagnosis=witness, exploration=initial, selected=0, proposals=[],
                  prediction="More complete signed instruments within sixteen edit attempts")
    if witness is None:
        return inherited, result
    result["examples"] = [[[int(k), int(a[k])] for k in np.flatnonzero(a)]+[y]
                          for a, y in observations]
    path, evidence = simplify(observations, inherited)
    result["learning"] = evidence
    champion, rank = inherited, None
    for j, program in enumerate([inherited]+path):
        report = summarize([walk(task, program)[0] for task in valid])
        result["proposals"].append(report)
        if j == 0:
            base = rank = report["grade"]
        elif report["grade"][0] > base[0] and report["grade"] > rank:
            champion, rank = program, report["grade"]
            result["selected"] = j
    check(len(result["proposals"]) == len(path)+1, "Missing ranking")
    return champion, result
