"""Which facts survive a change of representation? Run from the Lab root."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import decision_memory
import sparse_transfer as trial
from _lib.clock_signatures import (autocorrelation, claim_loss, fourth_correlation,
                                   moment_gram)
from _lib.modular_rank import rank_mod
from _lib.observability import conflict, least_cost, mixture_kernel

RECEIPT = HERE / "observability.json"
FEATURES = ("C1", "C2", "C3", "C4", "C5", "D")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def witness(kernel, gram, higher):
    """Split a short integer relation into two probability distributions."""
    row = min(kernel.tolist(), key=lambda v: (sum(x != 0 for x in v), sum(map(abs, v))))
    target = max(range(len(row)), key=lambda i: abs(row[i]))
    if row[target] < 0:
        row = [-v for v in row]
    a, b = ([max(0, sign*v) for v in row] for sign in (1, -1))
    mass = sum(a)
    require(mass == sum(b) > 0, "Unbalanced probability mixture")
    require(np.array_equal(gram.astype(object) @ a, gram.astype(object) @ b), "Different laws")
    require((higher.astype(object) @ row).any(), "No separation at next order")
    return dict(packet=target, accuracy=[str(Fraction(a[target], mass)), "0"],
                denominator=mass, signed_counts={str(i): v for i, v in enumerate(row) if v})


def study(words, labels, last):
    first = np.unique(labels, return_index=True)[1]
    x = words[first]
    n = len(x)
    require(np.array_equal(labels[first], np.arange(n)), "Noncanonical packet IDs")
    c, d = autocorrelation(x)[:, 1:], fourth_correlation(x)
    features = np.column_stack((c, d))
    require(trial.same_partition(labels, trial.canonical(words)), "Orbit mismatch")
    descriptors = np.column_stack((autocorrelation(words), fourth_correlation(words)))
    require(trial.same_partition(labels, trial.classes(descriptors)), "Lost or split orbit")
    first_tie = conflict(map(tuple, c), range(n))
    cost, subset = least_cost(features, range(n), (1,)*6)
    loss = claim_loss(x)
    other = loss[~np.eye(n, dtype=bool)]
    require(not loss.diagonal().any() and other.min() > 0, "Uncertified claim")
    profile = []
    for h in range(0, last+1, 2):
        g = moment_gram(x, h)
        require(np.array_equal(g, g.T), "Asymmetric moment Gram")
        directions = mixture_kernel(g)
        count = len(np.unique(g, axis=0))
        known = int((~np.any(directions != 0, axis=0)).sum())
        require(known == (n if h == last else 0), "Unexpected identifiable coordinate")
        profile.append(dict(order=h, pure=count, rank=n-len(directions), known_rates=known))
        if h == 2 and first_tie is None:
            # On the published alphabet a pure class can still mimic a mixture.
            require(np.array_equal(2*g[1], g[0]+g[6]), "Lost order-two ambiguity")
        if h == 4:
            # Every loss row must be estimable from order-four moments.
            require(not (loss.astype(object) @ directions.T).any(), "Loss varies in kernel")
        if h == last-2:
            example = witness(directions, g, moment_gram(x, last))
    return dict(words=len(words), shapes=n, profile=profile, minimum_columns=cost,
                chosen=[FEATURES[i] for i in subset],
                first_pair_tie=first_tie, wrong_claim_range=[int(other.min()), int(other.max())],
                last_ambiguity=example)


def run():
    trial.verify()
    prior, _ = trial.lower(*trial.private(trial.PANEL), seed=trial.PANEL+1)
    model = trial.Instrument(prior)
    _, pooled = trial.exact_pool(model.a)
    ranks = [rank_mod(a) for a in (model.a, pooled)]
    require(ranks == [12, 12], "Lost a calibrated sensor coordinate")
    dense = study(*trial.alphabet(), 6)
    baseline = json.loads((trial.COMPASS / "studies/memory/autonomous_trust/spectrum.json").read_text())
    for row in dense["profile"]:
        for h in (row["order"], row["order"]+1):
            require([row["pure"], row["rank"]] == [baseline["distinct"][h], baseline["rank"][h]],
                    "Different published spectrum")
    a, labels, _ = trial.sparse()
    sparse = study(a, labels["triple"], 8)
    return dict(sensor_ranks=ranks, dense=dense, sparse=sparse,
                next_edge=list(map(str, decision_memory.next_edge_probabilities())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    text = json.dumps(run(), indent=2, sort_keys=True) + "\n"
    if args.check:
        require(text == RECEIPT.read_text(), "Observability receipt differs")
        print("Verified sensor, both alphabets, ranks, losses and counterexamples.")
    else:
        print(text, end="")
