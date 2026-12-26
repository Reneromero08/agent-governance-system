"""Score fixed partitions and paired, already-issued forecasts. No learning or model selection."""
from collections import Counter
import math


def _id(value):
    if type(value) is int or (type(value) is str and value and value.strip() == value):
        return value
    raise ValueError("Expected an integer or nonempty text identifier")


def _pairs(n):
    return n * (n - 1) // 2


def grouping(truth, groups):
    """Score unordered pairs in linear space. Unmatched singletons still need a group."""
    if not isinstance(truth, dict) or not truth:
        raise ValueError("Expected a nonempty item-to-class mapping")
    counts = Counter(_id(truth[_id(item)]) for item in truth)
    seen = set()
    hits = proposed = 0
    for group in groups:
        if isinstance(group, (str, bytes)):
            raise ValueError("Expected a group of items")
        local = Counter()
        for item in group:
            if _id(item) not in truth or item in seen:
                raise ValueError("Unknown or repeated group member")
            seen.add(item)
            local[truth[item]] += 1
        if not local:
            raise ValueError("Empty group")
        hits += sum(_pairs(k) for k in local.values())
        proposed += _pairs(sum(local.values()))
    if seen != truth.keys():
        raise ValueError("Incomplete partition")
    possible = sum(_pairs(k) for k in counts.values())
    total = _pairs(len(truth))
    return dict(items=len(seen), correct=hits, extra=proposed - hits, missed=possible - hits,
                separated=total - possible - proposed + hits,
                precision=hits / proposed if proposed else None, recall=hits / possible if possible else None)


def _series(rows):
    result = {}
    for key, value in rows:
        if _id(key) in result:
            raise ValueError("Repeated case ID")
        if type(value) is not int and (type(value) is not float or not math.isfinite(value)):
            raise ValueError("Expected a finite scalar")
        result[key] = value
    if not result:
        raise ValueError("Missing held-out rows")
    return result


def heldout(*, training_ids, actual, predictions, candidate):
    """Compare ordered (ID, value) streams. Exact wins and losses for masks, errors for real data."""
    truth = _series(actual)
    if any(_id(key) in truth for key in training_ids):
        raise ValueError("Training and held-out IDs overlap")
    if not isinstance(predictions, dict) or _id(candidate) not in predictions or len(predictions) < 2:
        raise ValueError("Expected a candidate and at least one comparator")
    arms = {_id(name): _series(rows) for name, rows in predictions.items()}
    exact, errors, paired = {}, {}, {}
    for name, values in arms.items():
        if list(values) != list(truth):
            raise ValueError("Missing, unexpected or reordered predictions")
        if any(type(values[k]) is not type(v) for k, v in truth.items()):
            raise ValueError("Prediction type mismatch")
        losses = [abs(values[k] - v) for k, v in truth.items()]
        if any(type(x) is float and not math.isfinite(x) for x in losses):
            raise ValueError("Nonfinite error")
        exact[name] = losses.count(0)
        errors[name] = max(losses)
    for name, values in arms.items():
        if name != candidate:
            pattern = Counter((arms[candidate][k] == v, values[k] == v) for k, v in truth.items())
            paired[name] = dict(repaired=pattern[True, False], regressed=pattern[False, True],
                                both=pattern[True, True], neither=pattern[False, False])
    return dict(count=len(truth), exact=exact, max_error=errors, paired=paired)
