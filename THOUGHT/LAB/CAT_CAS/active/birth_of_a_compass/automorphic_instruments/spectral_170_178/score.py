"""Unblind controls, price each allocation, and compare the withheld coordinates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from collections import Counter
from decimal import Decimal

import numpy as np

from band170 import (COUNT, FULL, HERE, PRIMES, REF, RULES, SEEDS, STREAMS, WAVES,
                     digest, load, pins, record, require, sources)
from observe170 import STEPS
from guess170 import GUESSES, LIMIT
from choose170 import SEALED, bank, seal, warn
from forecast170 import PREDICTIONS
from strict_match import signature_ok

OUT = HERE/"results.json"
MARGIN = Decimal(".03")
TRIALS = 2000


def maximum(x, y):
    return max(abs(Decimal(str(a))-Decimal(str(b))) for a, b in zip(x, y, strict=True))


def reference():
    seeds, release, streams, wave, ref = map(load, (SEEDS, FULL, STREAMS, WAVES, REF))
    require(all(packet["sources"] == sources() for packet in (seeds, release, streams, wave, ref))
            and wave["inputs_sha256"] == digest(SEEDS) and ref["inputs_sha256"] == digest(FULL)
            and "2.17.3" in ref["version"], "Input mismatch")
    require(len(ref["benchmark"]) == len(release["benchmark"]) == 4 and
            len(wave["forms"]) == len(ref["forms"]) == len(release["forms"]) == COUNT, "Sizes")
    rows, mesh, controls, errors, failures = {}, [], [], [], []
    for r, truth in zip(ref["forms"]+ref["benchmark"],
                        release["forms"]+release["benchmark"], strict=True):
        idx = truth["index"]
        a, b = r["searches"]
        require(idx == r["index"] and (tuple(a["rule"]), tuple(b["rule"])) == RULES
                and all(signature_ok(list(map(float, x["zeros"])), 4) for x in (a, b)),
                "Reference order")
        gap = maximum(a["zeros"], b["zeros"])
        require(gap == Decimal(r["mesh_gap"]), "Mesh mismatch")
        mesh.append(gap)
        if gap > Decimal(".000001"):
            failures.append(["mesh", idx, str(gap)])
        if "published" in truth:
            delta = maximum(truth["published"], b["zeros"])
            require(delta == Decimal(r["published_gap"]), "Control mismatch")
            controls.append(delta)
            if delta > Decimal(".000001"):
                failures.append(["control", idx, str(delta)])
        else:
            rows[idx] = b["zeros"]
    ids = [r["index"] for r in wave["forms"]]
    require(len(set(ids)) == len(rows) == COUNT and set(ids) == rows.keys()
            and len(controls) == 4, "Identifiers")
    for r in wave["forms"]:
        receipt = r["receipt"]
        require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Wave tape")
        z = r["first_three"]
        if not signature_ok(z, 3):
            failures.append(["incomplete", r["index"]])
            continue
        dev = maximum(rows[r["index"]][:3], z)
        errors.append(dev)
        if dev >= Decimal(".001"):
            failures.append(["wave", r["index"], str(dev)])
    forms = [release["forms"][i] for i in np.random.default_rng(538081).permutation(COUNT)]
    for f, s in zip(forms, streams["streams"], strict=True):
        require([f["coefficients"][p-1] for p in PRIMES] == s, "Catalogue mapping")
    require(seeds["forms"] == [dict(index=f["index"], r=f["r"]) for f in release["forms"]],
            "Spectral input")
    summary = dict(valid=not failures, failures=failures, mesh_max=str(max(mesh)),
                   controls_max=str(max(controls)), wave_max=str(max(errors, default=None)),
                   wave_pass=sum(e < Decimal(".001") for e in errors))
    return forms, ids, rows, summary


def fourth_error(prediction, reference):
    if not signature_ok(prediction, 4):
        return None
    return abs(Decimal(str(prediction[3]))-Decimal(reference[3]))


def grade(choice, forecasts, labels, wave_ids, zeros, wave_guess=False):
    selected = {j: wave_ids[i] for i, j in choice["pairs"]}
    require(len(set(selected.values())) == len(selected) == len(choice["pairs"]), "Matching")
    errors, success, hits, bad = [], [], [], []
    wrong = correct = 0
    for j, (idx, n) in enumerate(zip(labels, choice["budgets"], strict=True)):
        name = "wave" if wave_guess else n
        error = fourth_error(forecasts[j].get(name, []), zeros[idx])
        passed = error is not None and error <= MARGIN
        ok = selected.get(j) == idx
        if error is not None:
            errors.append(error)
        correct += int(ok)
        wrong += int(j in selected and not ok)
        hits.append(passed)
        success.append(ok and passed)
        if not success[-1]:
            bad.append(dict(index=idx, arm=name, assignment=selected.get(j),
                            error=str(error) if error is not None else None))
    extras = [[wave_ids[i], labels[j], d] for i, j, d in choice["eligible"] if wave_ids[i] != labels[j]]
    summary = dict(correct=correct, wrong=wrong, withheld=COUNT-len(selected), extra_edges=extras,
                   fourth_true_id=sum(hits), fourth_failed_after_id=correct-sum(success),
                   fourth_max=str(max(errors, default=None)), end_to_end=sum(success),
                   failures=bad, prefixes=dict(Counter(choice["budgets"])),
                   mean=choice["coefficients"]/COUNT, **{k: choice[k] for k in
                   ("coefficients", "fits", "triple_scans", "feedback_bits")})
    return summary, hits, success


def effect(x, y, seed):
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(len(x) == len(y) > 1 and np.isfinite(x).all() and np.isfinite(y).all(), "Estimates")
    delta = abs(x-y)
    mse = np.mean(delta**2)
    rng = np.random.default_rng(seed)
    null = np.array([np.mean((rng.permutation(x)-y)**2) for _ in range(TRIALS)])
    return dict(count=len(x), correlation=float(np.corrcoef(x, y)[0, 1]),
                sign=int(sum(x*y > 0)), mean_absolute=float(delta.mean()),
                median_absolute=float(np.median(delta)), maximum=float(delta.max()),
                within_01=int(sum(delta <= .01)), clipped=int(sum(abs(x) == 2)),
                mse=float(mse), zero_mse=float(np.mean(y**2)), seed=seed, trials=TRIALS,
                shuffled_mse=float(null.mean()), shuffled_as_good=int(sum(null <= mse)))


def pairs(matrix):
    rows = (matrix == matrix.min(axis=1, keepdims=True)) & (matrix <= LIMIT)
    cols = (matrix == matrix.min(axis=0, keepdims=True)) & (matrix <= LIMIT)
    return rows & cols & (rows.sum(axis=1, keepdims=True) == 1) & (cols.sum(axis=0, keepdims=True) == 1)


def shuffle(arms, keys, flags, truth, seed):
    # Preserve the full multiset of purchases, rematching from scratch.
    stack = []
    for key in keys:
        d = np.full((COUNT, COUNT), LIMIT+1, dtype=np.int64)
        for i, j, gap in arms[key]["eligible"]:
            d[i, j] = gap
        require(np.argwhere(pairs(d)).tolist() == arms[key]["pairs"], "Fast score differs")
        stack.append(d.T)
    stack = np.array(stack)
    fourth = np.asarray([flags[key] for key in keys])
    budgets = [keys.index(x) for x in arms[seed[0]]["budgets"]]
    cols = np.arange(COUNT)
    rng, histogram = np.random.default_rng(seed[1]), Counter()
    for _ in range(TRIALS):
        p = rng.permutation(budgets)
        matched = pairs(stack[p, cols].T)
        histogram[int((matched[truth, cols] & fourth[p, cols]).sum())] += 1
    return dict(histogram={str(k): v for k, v in sorted(histogram.items())}, trials=TRIALS,
                mean=sum(k*v for k, v in histogram.items())/TRIALS,
                maximum=max(histogram), seed=seed[1])


def evaluate():
    frozen = pins("score.py", "decisions.json", "predictions.json", "reference_inputs.json",
                  "references.json", "seeds.json", "streams.json", "waves.json", "band170.py")
    locked = load(SEALED)
    require(locked == seal(), "Unsealed matches")
    prediction = load(PREDICTIONS)
    require(prediction["sources"] == pins(*prediction["sources"]), "Changed predictions")
    forecasts = prediction["rows"]
    inputs = bank()
    for row, fixed in zip(forecasts, inputs, strict=True):
        for name in fixed:
            require(row[name][:3] == fixed[name]["eight"], "First-three drift")
    forms, wave_ids, zeros, checks = reference()
    labels = [x["index"] for x in forms]
    truth = [wave_ids.index(idx) for idx in labels]
    arms = locked["policies"]
    grades, flags, passes = {}, {}, {}
    for name, choice in arms.items():
        grades[name], flags[name], passes[name] = grade(choice, forecasts, labels, wave_ids, zeros)
    assisted, _, assisted_pass = grade(arms["10"], forecasts, labels, wave_ids, zeros, True)
    mask = [j for i, j in arms["10"]["pairs"]]
    guesses = load(GUESSES)["estimates"]
    require(sorted(mask) == [j for j, q in enumerate(guesses) if q is not None], "Inverse cohort")
    y = [float(r["coefficients"][30]) for r in forms]
    imputed = [x["imputed"]["value"] for x in inputs]
    inverse = dict(wave=effect([guesses[j]["value"] for j in mask],
                               [y[j] for j in mask], 538091),
                   arithmetic=effect(imputed, y, 538092),
                   wave_pass=assisted["end_to_end"], wave_failed=assisted["failures"],
                   wave_rescued=sorted(labels[j] for j in mask if assisted_pass[j] and
                                       not passes["10"][j]),
                   wave_lost=sorted(labels[j] for j in mask if not assisted_pass[j] and
                                    passes["10"][j]))
    shuffles = {arm: shuffle(arms, keys, flags, truth, (arm, seed)) for arm, keys, seed in
                (("joint", list(map(str, STEPS)), 538093),
                 ("adjacent", ["10", "11"], 538094),
                 ("repair", ["imputed", "11"], 538095))}
    for name in ("adjacent", "separated", "public"):
        require(sum(map(int, arms[name]["budgets"])) == COUNT*10+55, "Spend mismatch")
    initial = {j: wave_ids[i] for i, j in arms["10"]["pairs"]}
    alerts = [j for j in range(COUNT) if warn(inputs[j]["10"])]
    warning = dict(count=len(alerts), invalid=sum(not r["10"]["valid"] for r in inputs),
                   already_correct=sum(passes["10"][j] for j in alerts),
                   missed_failures=sorted(labels[j] for j in range(COUNT)
                                          if j not in alerts and not passes["10"][j]),
                   correct_id_failed_fourth=sorted(labels[j] for j in range(COUNT)
                      if initial.get(j) == labels[j] and not flags["10"][j]),
                   recovered_over_match=sorted(labels[j] for j in range(COUNT)
                      if passes["joint"][j] and not passes["match"][j]),
                   lost_vs_match=sorted(labels[j] for j in range(COUNT)
                      if passes["match"][j] and not passes["joint"][j]))
    primary = grades["joint"]
    target = checks["valid"] and primary["end_to_end"] == COUNT and primary["mean"] < 12
    require(pins(*frozen) == frozen, "Drift")
    return dict(sources=frozen, checks=checks, target=target, summaries=grades,
                inverse=inverse, shuffles=shuffles, warning=warning)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    record(OUT, result, args.write)
    print(result["checks"], result["target"])
    for name, row in result["summaries"].items():
        print(name, *(row[k] for k in ("coefficients", "correct", "wrong", "withheld",
                                      "fourth_true_id", "end_to_end", "fourth_max")))
    print(result["inverse"]["wave"], result["inverse"]["arithmetic"])
