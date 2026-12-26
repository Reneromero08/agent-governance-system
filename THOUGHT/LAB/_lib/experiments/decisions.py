"""Score already issued plans on named grouping axes and fixed regret thresholds."""
from math import isfinite

from .blind import grouped_heldout


def _regret(x):
    if (type(x) is int or type(x) is float and isfinite(x)) and x >= 0:
        return x
    raise ValueError("Expected a finite nonnegative regret or tolerance")


def _named(mapping):
    if not isinstance(mapping, dict) or not mapping or any(
            type(key) is not str or not key or key != key.strip() for key in mapping):
        raise ValueError("Expected a nonempty mapping with named entries")
    return mapping.items()


def evaluate(*, axes, regrets, thresholds, candidate, unit, initial=None, erasures=()):
    """Each axis supplies (training, test) sequences of (case, group) pairs.

    The same ordered cases must appear on every axis. The unit declares
    whether whole groups or only cases were held out. Groups may overlap
    across axes. Never add their counts together as independent observations.
    """
    panels = {k: (list(a), list(b)) for k, (a, b) in _named(axes)}
    streams = {k: [(i, _regret(x)) for i, x in rows] for k, rows in _named(regrets)}
    thresholds = {k: _regret(x) for k, x in _named(thresholds)}
    erasures = tuple(erasures)
    if initial is not None or erasures:
        labels = (candidate, initial, *erasures)
        if (not erasures or len(labels) != len(set(labels))
                or any(k not in streams for k in labels)):
            raise ValueError("Supply distinct candidate, initial and erasure arms")
    if candidate not in streams:
        raise ValueError("Unknown candidate")
    reference, results, overlaps = None, {k: {} for k in panels}, {}
    for name, tolerance in thresholds.items():
        predictions = {arm: [(i, int(x <= tolerance)) for i, x in rows] for arm, rows in streams.items()}
        actual = [(i, 1) for i, _ in predictions[candidate]]
        for axis, (training, groups) in panels.items():
            score = grouped_heldout(training=training, groups=groups, actual=actual,
                                   predictions=predictions, candidate=candidate, unit=unit)
            ids = [i for i, _ in training]
            if reference is not None and ids != reference:
                raise ValueError("Axes must share ordered training IDs")
            reference = ids
            results[axis][name] = score
        if erasures:
            hits = {arm: {i for i, bit in rows if bit} for arm, rows in predictions.items()}
            corrected = hits[candidate] - hits[initial]
            broken = {arm: corrected - hits[arm] for arm in erasures}
            joint = corrected.intersection(*broken.values())
            overlaps[name] = dict(corrected=len(corrected), broken={k: len(v) for k, v in broken.items()},
                                  joint=[i for i, _ in actual if i in joint])
    return dict(panels=results, corrections=overlaps)
