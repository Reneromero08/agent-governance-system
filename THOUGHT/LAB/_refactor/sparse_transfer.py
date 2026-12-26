"""Independent Compass sparse-message comparison using the frozen sensor law.

Run ../../.venv-linux/bin/python -IB _refactor/sparse_transfer.py --check from the Lab.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
sys.path.insert(0, str(LAB))
from CAT_CAS._lib.compass_paths import sensor_paths, study

sys.path[:0] = sensor_paths("forecast_validation")
from _lib.clock_signatures import autocorrelation, signatures, sparse_signatures
from _lib.likelihood import classes, exact_pool
from _lib.qgt_lib.python.qgt_phase import compute_bispectrum
from validation_source import borrow, check, journal
from freeze_transfer import draw
from learner_repair import Instrument, Q
from phase_code import alphabet, cycle
from score_repair import gram, physical_coordinates
from validate_law import gram as learned_gram, group, words
from world_repair import lower, private

BUDGETS = (256, 2048)
LOCAL = 32
PANEL = 8_612_000
LOCKS = {
    "forecast_validation": "0e725f5308b6fc63d5d64d6076ce2fd9b06c3b71ca81e30cef3cb965befa747f",
    "repair_geometry": "f4fe28fcf31df3795f61770399da480ab3e657c860293e6c1e94922c833f2cfe",
}
RECEIPT = HERE / "sparse_transfer.json"


def verify():
    phase = LAB / "_lib/qgt_lib/python/qgt_phase.py"
    check(sha256(phase.read_bytes()).hexdigest() ==
          "93e6657e3c869499c1d9682a957f6b85a674cfd261734bfaa8c2e38dd8b25922", "Q51 drift")
    for folder, expected in LOCKS.items():
        root = COMPASS / study(folder)
        manifest = (root / "SHA256SUMS").read_bytes()
        check(sha256(manifest).hexdigest() == expected, "Different manifest")
        for line in manifest.decode().splitlines():
            sha, file = line.split("  ")
            check(sha256((root / file).read_bytes()).hexdigest() == sha, "Drift at " + file)


def canonical(a):
    # Independent reference partition: smallest base-three word over all 44 actions.
    place = 3**np.arange(10, -1, -1)
    best = (a+1) @ place
    for w in (a, a[:, ::-1]):
        for j in range(11):
            code = (np.roll(w, j, axis=1)+1) @ place
            best = np.minimum(best, np.minimum(code, 3**11-1-code))
    return best


def same_partition(x, y):
    # Relabel in order of appearance, so equal counts alone never pass.
    return np.array_equal(classes(zip(x)), classes(zip(y)))


def census():
    a = np.array(list(product((-1, 0, 1), repeat=11)), dtype=np.int32)
    ref = canonical(a)
    pair = classes(autocorrelation(a))
    augmented = classes(signatures(a))
    check(same_partition(ref, augmented), "Collision or broken symmetry")
    representatives = np.flatnonzero(ref == np.arange(len(a)))
    counts = np.bincount(pair[representatives])
    tied = representatives[counts[pair[representatives]] > 1]
    check((len(a), len(representatives), len(counts), len(tied)) ==
          (177147, 4270, 4020, 495), "Unexpected census")
    # Q51 returns the sample mean. Compare one representative at a time.
    for w in a[tied]:
        fft = np.fft.fft(w)
        b = compute_bispectrum(fft[None, :])
        shifts = np.array([np.roll(w, -k) for k in range(11)])
        moments = (shifts*w) @ shifts.T
        check(np.allclose(np.fft.fft2(moments), b, atol=1e-10, rtol=0), "QGT mismatch")
        check(not compute_bispectrum(np.stack((fft, -fft))).any(), "Sign control")
    dense, ids = alphabet()
    check(same_partition(classes(autocorrelation(dense)), ids), "Published alphabet drift")
    return dict(words=len(a), orbits=len(representatives), pair_groups=len(counts),
                qgt_checked=len(tied), augmented_groups=len(set(augmented)),
                published_groups=len(set(ids)))


def sparse():
    # Keep the same codebook and prior even on the collision challenge.
    a = np.array([w for w in product((-1, 0, 1), repeat=11)
                  if w.count(1) == w.count(-1) == 3], dtype=np.int64)
    pair = classes(autocorrelation(a))
    full = classes(sparse_signatures(a))
    # Preserve the published "triple" arm's exact codes, including tie order.
    check(np.array_equal(full, classes(signatures(a)[:, :8])), "Changed packet IDs")
    check(same_partition(full, canonical(a)), "Wrong sparse class")
    check((len(a), len(set(pair)), len(set(full))) == (9240, 220, 230), "Alphabet drift")
    first = np.unique(full, return_index=True)[1]
    per_pair = np.bincount(pair[first])
    tied = first[per_pair[pair[first]] > 1]
    check(len(tied) == 20 and per_pair.max() == 2, "Wrong ambiguity set")
    return a, {"pair": pair, "triple": full}, tied


def observation(panel, bias, dictionary, times):
    """Compute first, then return the physical transform only for the scorer."""
    prior, _ = lower(*private(panel), seed=panel+1)
    model = Instrument(prior)
    u = cycle(learned_gram(model))
    ids, rows = exact_pool(model.a)
    old = group(model)
    check(np.array_equal(ids, old.ids) and np.array_equal(rows, old.a), "Frozen pool drift")
    raw, _ = borrow(draw(panel, model.action, bias, max(times)), [8_612_001, panel])
    seen = ids[words(raw)]
    # Evaluate only rows seen on this tape, in increasing row order.
    kept, inverse = np.unique(seen, return_inverse=True)
    x = np.array([[v/r[0] for v in r[1:]] for r in rows[kept]])
    per_word = np.log1p(x @ (u @ dictionary.T))
    logs = {n: np.bincount(inverse[:n], minlength=len(kept)) @ per_word for n in times}
    check(all(np.isfinite(z).all() for z in logs.values()), "Impossible hypothesis")
    t = physical_coordinates(panel, model.family, model.basis)
    return logs, u, t


def packet(logs, labels):
    return int(np.argmax(np.bincount(labels, weights=np.exp(logs-logs.max()))))


def predict(dictionary, u, logs, subset=slice(None)):
    values = logs[subset]
    weights = np.exp(values-values.max())
    est = u @ (weights @ dictionary[subset] / weights.sum())
    return np.rint(Q*np.clip(est, -1, 1)).astype(np.int64)


def sample(i, a, tied):
    # Draw a shape before naming either device. The frame converts cycle
    # order to physical coordinates in the generator only.
    rng = np.random.default_rng([8_612_002, i])
    w = a[rng.integers(len(a))] if i < 128 else a[tied[(i-128) % len(tied)]]
    frame = cycle(gram()[0])

    def relabel():
        q = w if rng.integers(2) else w[::-1]
        return frame @ (rng.choice([-1, 1])*np.roll(q, rng.integers(11)))

    return relabel(), relabel()


def compare(i, a, labels, tied):
    left, right = sample(i, a, tied)
    sent, us, ts = observation(PANEL+2*i, left, a, BUDGETS)
    messages = {n: {k: packet(sent[n], ids) for k, ids in labels.items()} for n in BUDGETS}
    times = [LOCAL] + [n+LOCAL for n in BUDGETS]
    recv, u, t = observation(PANEL+2*i+1, right, a, times)
    out = {}
    for n in BUDGETS:
        estimates = {"local": predict(a, u, recv[LOCAL]), "equal_cost": predict(a, u, recv[n+LOCAL])}
        for k, ids in labels.items():
            estimates[k] = predict(a, u, recv[LOCAL], ids == messages[n][k])
        out[n] = estimates
    # No private labels or scores reach either packet choice or forecast.
    l = us.T @ ts.T @ left
    r = u.T @ t.T @ right
    check(canonical(np.array([l]))[0] == canonical(np.array([r]))[0], "Unshared shape")
    g, _ = gram()
    truth = right*Q
    ideal = int(truth @ g @ truth)
    scores = {}
    for n, estimates in out.items():
        scores[n] = {}
        for k, w in estimates.items():
            d = truth - t @ w
            scores[n][k] = ideal - int(d @ g @ d)
    return ideal, scores, journal([i, messages, {n: {k: w.tolist() for k, w in est.items()}
                                                 for n, est in out.items()}])


def summarize(results):
    total = sum(ideal for ideal, _, _ in results)
    denom = gram()[1]
    summary = {}
    for n in BUDGETS:
        gains = {k: [s[n][k] for _, s, _ in results] for k in ("local", "pair", "triple", "equal_cost")}
        delta = [x-y for x, y in zip(gains["triple"], gains["pair"])]
        summary[n] = dict(recovery={k: round(sum(g)/total, 9) for k, g in gains.items()},
                          hurt={k: sum(x < 0 for x in g) for k, g in gains.items()},
                          wins=sum(x > 0 for x in delta), ties=delta.count(0),
                          mean_delta=round(mean(delta)/denom, 15),
                          se_delta=round(stdev(delta)/sqrt(len(delta))/denom, 15))
    return dict(pairs=len(results), scores=summary,
                predictions=sha256(b"".join(r[2] for r in results)).hexdigest())


def run():
    verify()
    geometry = census()
    a, labels, tied = sparse()
    results = []
    for i in range(128+8*len(tied)):
        results.append(compare(i, a, labels, tied))
        if (i+1) % 32 == 0:
            print("Compared", i+1, "pairs", file=sys.stderr, flush=True)
    verify()
    return json.dumps(dict(locks=LOCKS, geometry=geometry, uniform=summarize(results[:128]),
                           collision=summarize(results[128:])), sort_keys=True, indent=2) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = run()
    if args.check:
        check(result == RECEIPT.read_text(), "Sparse comparison drift")
        print("All groups, forecasts and scores verified.")
    else:
        print(result, end="")
