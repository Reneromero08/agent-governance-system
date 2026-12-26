"""Synthetic scoring after predictions have been frozen. Never fit from these labels."""
from _lib.experiments.blind import grouping, grouped_heldout
from .measurement import readings


def evaluate(root):
    groups = grouping({1: "north", 2: "north", 3: "south", 4: "south"}, [[1, 2], [3], [4]])
    predictions = {"candidate": [(1, 2), (2, 5), (3, 0), (4, 4)],
                   "baseline": [(1, 2), (2, 4), (3, 1), (4, 3)]}
    # Dependence groups come from the acquisition design, never predicted labels.
    releases = [(1, "A"), (2, "B"), (3, "A"), (4, "B")]
    return dict(groups=groups, forecasts=grouped_heldout(
        training=[(0, "prior")], groups=releases, actual=enumerate(readings(root), start=1),
        predictions=predictions, candidate="candidate"))
