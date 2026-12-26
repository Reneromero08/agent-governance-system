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


def _streams(training_ids, actual, predictions, candidate):
    truth = _series(actual)
    if any(_id(key) in truth for key in training_ids):
        raise ValueError("Training and held-out IDs overlap")
    if not isinstance(predictions, dict) or _id(candidate) not in predictions or len(predictions) < 2:
        raise ValueError("Expected a candidate and at least one comparator")
    arms = {_id(name): _series(rows) for name, rows in predictions.items()}
    return truth, arms


def _score(truth, arms, candidate):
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


def heldout(*, training_ids, actual, predictions, candidate):
    """Compare ordered (ID, value) streams. Exact wins and losses for masks, errors for real data."""
    truth, arms = _streams(training_ids, actual, predictions, candidate)
    return _score(truth, arms, candidate)


def _assignments(rows):
    assignments = {}
    for pair in rows:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("Expected (case ID, group ID) pairs")
        key, group = map(_id, pair)
        if key in assignments:
            raise ValueError("Repeated assignment")
        assignments[key] = group
    return assignments


def grouped_heldout(*, training, groups, actual, predictions, candidate, unit="group"):
    """Compare sealed forecasts within each declared group, with no independence assumption.

    Training and evaluation assignments are (case ID, group ID) pairs.
    Supply only the candidate and preregistered comparators. All ties for
    most exact matches are reported. Use max_error for continuous outcomes.
    """
    if unit not in ("group", "case"):
        raise ValueError("Hold out groups or cases")
    train = _assignments(training)
    membership = _assignments(groups)
    truth, arms = _streams(train, actual, predictions, candidate)
    if list(membership) != list(truth):
        raise ValueError("Missing, unexpected or reordered group assignments")
    members = {}
    for key, group in membership.items():
        members.setdefault(group, []).append(key)
    seen = set(train.values())
    overlap = [group for group in members if group in seen]
    if overlap and unit == "group":
        raise ValueError("Training and held-out groups overlap")
    # Validate complete streams before slicing. A per-group check alone
    # could miss reordered, missing or extra rows across group boundaries.
    summary = _score(truth, arms, candidate)
    outcomes = {name: dict(wins=0, ties=0, losses=0) for name in summary["paired"]}
    per_group = []
    for group, keys in members.items():
        scores = _score({k: truth[k] for k in keys},
                        {name: {k: arm[k] for k in keys} for name, arm in arms.items()}, candidate)
        for name, pair in scores["paired"].items():
            net = pair["repaired"] - pair["regressed"]
            outcomes[name]["wins" if net > 0 else "losses" if net < 0 else "ties"] += 1
        per_group.append(dict(group=group, **scores))
    best = max(summary["exact"][name] for name in outcomes)
    return dict(**summary, unit=unit, group_count=len(members), training_overlap=overlap,
                best_exact_controls=[name for name in outcomes if summary["exact"][name] == best],
                group_outcomes=outcomes, by_group=per_group)
