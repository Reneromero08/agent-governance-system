"""GEOM-02. Replay the anonymous hierarchy census and check two deeper witnesses."""
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from itertools import combinations, product
import json
from math import gcd
from pathlib import Path
from random import Random

import numpy as np

if __package__:
    from .connection_checks import HOME, anonymous_scores
else:
    from connection_checks import HOME, anonymous_scores


STUDY = HOME / "studies/cooperation/unknown_geometry"
CENSUS_SHA = "cb7e30603814efe54f0283a4a43a575c8d0316da0d83ab5c088d0b5305c5366b"
CHECKER_SHA = "24e861cc7bc6f5bab3875d7e46b7cab059bf13b502bd992a6b44c5dcd0f7f603"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def panels(slots):
    """Match the recorded representative for each shape, including order of ties."""
    if len(slots) == 1:
        return {"": (), ".": (slots[0],)} if slots[0] < 31 else {"": ()}
    left, right = panels(slots[::2]), panels(slots[1::2])
    result = {}
    for x, y in product(left, right):
        shape = "+" + min(x, y) + max(x, y) if x and y else x + y
        result.setdefault(shape, left[x] + right[y])
    return result


def samples(record):
    """Recreate the public letters. No indices or costs are passed to the decoder."""
    rng = Random(2981000)
    pivots = range(-15, 16)
    tokens = rng.sample(list(product(pivots, (0, 32))), 62)
    columns = rng.sample(pivots, 31)
    names = [rng.sample(range(7), 7) for _ in columns]
    data = np.array([[letters[gcd(64, sum(row) - p).bit_length() - 1]
                      for p, letters in zip(columns, names)] for row in tokens], dtype=np.uint8)
    require(sha256(data.tobytes()).hexdigest() == record["symbols_sha256"], "Calibration mismatch")
    choices = panels(range(32))
    del choices[""]
    require(choices.keys() == record["census"].keys(), "Shape catalog differs")
    fingerprint = sha256()
    for index, key in enumerate(sorted(choices, key=lambda k: (len(k), k))):
        subset = choices[key]
        rng = Random(2981001 + index)
        cols = [columns.index(t - 15) for t in subset]
        rows = [i for i, (d, _) in enumerate(tokens) if d + 15 in subset]
        rng.shuffle(cols)
        rng.shuffle(rows)
        letters = np.array([np.array(rng.sample(range(7), 7), dtype=np.uint8)[data[rows, j]] for j in cols])
        fingerprint.update(letters.T.tobytes())
        yield key, letters
    require(fingerprint.hexdigest() == record["panels_sha256"], "Panel fingerprint mismatch")


def recover(letters):
    """Rebuild the reduced tree from pair scores without a reference family."""
    n = len(letters)
    values = anonymous_scores(letters)
    require(np.allclose(values, np.rint(values), atol=1e-9, rtol=0), "Nonintegral overlap")
    scores = np.zeros((n, n), dtype=int)
    scores[np.triu_indices(n, 1)] = np.rint(values).astype(int)
    scores += scores.T
    siblings = set()

    def split(group, threshold):
        if len(group) == 1:
            return "."
        pivot = group[0]
        left = [j for j in group if j == pivot or scores[pivot, j] > threshold]
        right = [j for j in group if j not in left]
        require(right and all(scores[i, j] == threshold for i, j in product(left, right)), "Bad split")
        if len(group) == 2:
            siblings.add(tuple(group))
        return "+" + "".join(sorted(split(side, threshold + 1) for side in (left, right)))

    shape = split(list(range(n)), 2)
    nearest = [np.flatnonzero(row == row.max()).tolist() for row in scores]
    mutual = {(i, j) for i, j in combinations(range(n), 2) if nearest[i] == [j] and nearest[j] == [i]}
    require(mutual == siblings, "Mutual nearest pairs disagree with the hierarchy")
    highest = {(i, j) for i, j in zip(*np.where(np.triu(scores, 1) == scores.max())) if i < j}
    require(highest <= siblings, "Unexpected highest score")
    histogram = tuple(sorted(Counter(map(round, values)).items()))
    return shape, len(siblings), len(siblings - highest), histogram


def summary(shape):
    """Keep two branching levels, then just family count and sibling-pair count."""
    stream = iter(shape)

    def read(level):
        if next(stream) == ".":
            return 1, 0
        left, right = read(level + 1), read(level + 1)
        if level < 2:
            return tuple(sorted((left, right), key=str))
        return left[0] + right[0], left[1] + right[1] + int(left[0] == right[0] == 1)

    result = read(0)
    require(next(stream, None) is None, "Trailing shape data")
    return result


def census():
    raw = (STUDY / "census.json").read_bytes()
    require(sha256(raw).hexdigest() == CENSUS_SHA, "Expected the fd3d03fa census")
    record = json.loads(raw)
    groups, histograms = defaultdict(list), defaultdict(list)
    pairs = siblings = misses = wrong = 0
    for expected, letters in samples(record):
        shape, count, missed, hist = recover(letters)
        require(shape == expected, "Reconstruction failed")
        depth = record["census"][shape][1]
        groups[summary(shape)].append(depth)
        histograms[len(letters), count, hist].append((shape, depth))
        pairs += len(letters) * (len(letters) - 1) // 2
        siblings += count
        misses += missed
        wrong += int(missed > 0)
    collisions = [rows for rows in histograms.values() if len({d for _, d in rows}) > 1]
    return dict(shapes=len(record["census"]), comparisons=pairs, siblings=siblings,
                missed_by_global_max=misses, panels_with_misses=wrong, groups=len(groups),
                singletons=sum(len(v) == 1 for v in groups.values()),
                mixed_depths=sum(len(set(v)) > 1 for v in groups.values()),
                histogram_counterexamples=collisions)


def design(shape):
    """List legal binary questions up to complement, in Rust witness order."""
    n = shape.count(".")
    # Fix the first private token's answer to zero. Other classes are free.
    classes = [[1 << (2*i + 1)] for i in range(n)]
    stock = [3] * n
    syntax, labels = iter(shape), iter(range(n))

    def visit():
        symbol = next(syntax)
        if symbol == ".":
            return [next(labels)]
        require(symbol == "+", "Unknown node")
        a, b = visit(), visit()
        if len(a) == len(b) == 1:
            stock[a[0]] += 1
        for side, other in ((a, b), (b, a)):
            mask = sum(3 << (2*j) for j in other)
            for p in side:
                classes[p].append(mask)
        return a + b

    visit()
    require(next(syntax, None) is None, "Trailing tree data")
    questions = [None]
    for p, cells in enumerate(classes):
        masks = [0]
        for cell in cells:
            masks.extend([m | cell for m in masks])
        questions.extend((p, m) for m in masks[1:])
    return stock, questions


def verify_policy(shape, words, depth):
    """Follow both replies, retaining exactly the tokens with zero or one mismatch."""
    bank, questions = design(shape)
    program = iter(words)

    def walk(live, stock, h):
        code = next(program, None)
        require(code is not None and h <= depth, "Truncated or over-depth policy")
        if code == 0:
            require(len(live) == 1, "Dead or ambiguous leaf")
            return h
        require(1 <= code // 2 < len(questions), "Unknown question")
        p, mask = questions[code // 2]
        require(stock[p] > 0, "Exhausted family")
        remaining = stock.copy()
        remaining[p] -= 1
        depths = []
        for bit in (code % 2, 1 - code % 2):
            child = {}
            for token, errors in live.items():
                mismatches = errors + (((mask >> token) & 1) != bit)
                if mismatches <= 1:
                    child[token] = mismatches
            depths.append(walk(child, remaining, h + 1))
        return max(depths)

    maximum = walk(dict.fromkeys(range(2 * len(bank)), 0), bank, 0)
    require(next(program, None) is None and maximum == depth, "Wrong policy length or bound")
    return sum(bank)


def openings(checker, shape, losses):
    """Count possible first splits at budget eight, before and after local constraints."""
    _, questions = design(shape)
    tokens = 2 * shape.count(".")
    require(tokens == 28, "Expected the 14-family comparison")
    # With seven more replies, a clean token needs eight transcripts, a spent one needs one.
    def fits(state):
        _, clean, spent = state
        return 8 * clean + spent <= 128

    raw = sum(mask.bit_count() == 14 for _, mask in questions[1:])
    options, _ = checker.moves(checker.initial(shape))
    feasible = [(a, b) for a, b in options if fits(a) and fits(b)]
    blocked = sum(any((7, state[0]) in losses for state in pair) for pair in feasible)
    return dict(balanced_questions=raw, distinct_local_splits=len(feasible),
                splits_with_rejection=blocked)


def counterexample():
    # Only the recorded lower-bound checker is loaded. No solver or trials run.
    path = STUDY / "rejections.py"
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == CHECKER_SHA,
            "Rejection checker changed")
    spec = importlib.util.spec_from_file_location("panel_rejections", path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    results, losses = [], set()
    for line in Path(__file__).with_name("height_six_witnesses.txt").read_bytes().splitlines():
        marker, key, *words = line.split()
        if marker == b"!":
            loss, = words
            losses.add((int(key), loss))
            continue
        shape, depth = key.decode(), int(marker)
        installed = verify_policy(shape, map(int, words), depth)
        stats = checker.certify(losses, {shape: depth})
        results.append(dict(shape=shape, installed=installed, depth=depth,
                            summary=summary(shape), rejection_rows=stats["rows"],
                            **openings(checker, shape, losses)))
        losses.clear()
    require(len(results) == 2 and not losses and results[0]["summary"] == results[1]["summary"]
            and results[0]["depth"] != results[1]["depth"], "No counterexample")
    return results


if __name__ == "__main__":
    print(json.dumps(dict(census=census(), height_six=counterexample()), indent=2))
