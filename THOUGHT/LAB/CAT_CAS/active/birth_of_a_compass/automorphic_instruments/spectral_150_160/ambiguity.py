"""Exploratory analysis of uniqueness failures after the registered score.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ambiguity.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate errors of prediction from ambiguities of identification
BRANCH_STATUS: OPEN
OFF_MOONSHOT: alternate matching rule examined after the primary result
"""
import argparse
from decimal import Decimal
from itertools import combinations

import numpy as np

from transfer_check import (HERE, MATCHES, REF, RESULTS, STATES, digest, load,
                            observations, previous, record, reference, require)
from strict_match import comparison


def nearest(row):
    valid = [x for x in row if x is not None]
    if not valid:
        return None
    best = min(valid)
    if best > 30000000 or row.count(best) != 1:
        return None
    return row.index(best)


def assignments(matrix):
    # The actual matrices are sparse. Stop counting if non-uniqueness is established.
    rows = [{j for j, d in enumerate(row) if d is not None and d <= 30000000}
            for row in matrix]
    rows.sort(key=len)

    def count(i, used):
        if i == len(rows):
            return 1
        n = 0
        for j in sorted(rows[i]-used):
            n += count(i+1, used | {j})
            if n > 1:
                return 2
        return n
    return count(0, set())


def decide(wave, prime):
    # No labels or fourth coordinates enter the alternative rule.
    matrix = [[comparison(x, y, 3) for y in prime] for x in wave]
    backwards = [nearest(list(col)) for col in zip(*matrix, strict=True)]
    pairs = []
    for i, row in enumerate(matrix):
        j = nearest(row)
        if j is not None and backwards[j] == i:
            pairs.append((i, j))
    return pairs, matrix


def diagnose():
    seal, _, wave, views = observations()
    require(seal == load(MATCHES) and digest(REF) == load(RESULTS)["reference_sha256"],
            "Registered run changed")
    order = np.random.default_rng(538054).permutation(STATES).tolist()
    predictions = {k: decide([w["first_three"] for w in wave], [p[j]["first_three"] for j in order])
                   for k, p in views.items()}
    labels = seal["labels"]
    roots, _ = reference(labels, wave)
    out = {}
    for key, (pairs, matrix) in predictions.items():
        correct = [(i, order[j]) for i, j in pairs if i == order[j]]
        passed = sum(views[key][j]["fourth"] is not None and
                     abs(Decimal(str(views[key][j]["fourth"]))-Decimal(roots[i][3]))
                     <= previous.MARGIN for i, j in correct)
        out[key] = dict(correct=len(correct), wrong=len(pairs)-len(correct), passed=passed,
                        complete_assignments_capped_at_two=assignments(matrix))
    close = []
    for i, j in combinations(range(STATES), 2):
        diff = [abs(Decimal(x)-Decimal(y)) for x, y in zip(roots[i], roots[j], strict=True)]
        if max(diff[:3]) <= previous.MARGIN:
            cells = {k: [[m[r][order.index(c)] for c in (i, j)] for r in (i, j)]
                     for k, (_, m) in predictions.items()}
            close.append(dict(labels=[labels[i], labels[j]], reference_gaps=[str(x) for x in diff],
                              gaps_in_billionths=cells))
    return dict(post_hoc=True, registered_sha256=digest(RESULTS), reciprocal_nearest=out,
                reference_pairs_within_cutoff=close)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = diagnose()
    record(HERE/"ambiguity.json", data, args.write)
    for name, row in data["reciprocal_nearest"].items():
        print(name, row)
