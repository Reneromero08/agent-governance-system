"""Synthetic scoring after predictions have been frozen. Never fit from these labels."""
from _lib.experiments.blind import grouping, heldout
from .measurement import readings


def evaluate(root):
    groups = grouping({1: "north", 2: "north", 3: "south", 4: "south"}, [[1, 2], [3], [4]])
    predictions = {"candidate": [(1, 2), (2, 5), (3, 0), (4, 4)],
                   "baseline": [(1, 2), (2, 4), (3, 1), (4, 3)]}
    return dict(groups=groups, forecasts=heldout(
        training_ids=[0], actual=enumerate(readings(root), start=1),
        predictions=predictions, candidate="candidate"))
