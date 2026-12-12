"""FRAME: calibration. Evaluator-only worlds and paid views for Rule Recall."""
import numpy as np

from .compass_beliefs import translations, visible, vote
from .compass_panels import mapped_row, plan, strata
from .compass_replay import buyer


STREAMS = range(1300, 1364)
ARMS = ("return", "novel", "shuffle", "alias")
WARM = 16


def schedule(s):
    spec = plan(s)
    first, second = np.random.default_rng(2_900_000_000 + s).integers(22, 29, 2).tolist()
    return dict(a=spec["a"], b=spec["b"], gap=WARM + first, fork=WARM + first + second)


def recall_row(s, i, initial, zero, one):
    row = mapped_row(s, i, initial, zero, one)
    spec = schedule(s)
    target, shuffled = row["truth"]
    if i < spec["fork"]:
        row["faces"] = [target if i < spec["gap"] else shuffled] * len(ARMS)
    else:
        # The alias differs at eight sites while preserving the purchased bit.
        draw = np.random.default_rng(3_000_000_000 + 1000 * s + i)
        mask = sum(1 << int(k) for group in strata(target)
                   for k in draw.choice([j for j in group if j != row["q"]], 4, replace=False))
        novel = translations(row["public"])[spec["b"] ^ 2]
        row["faces"] = [target, novel, shuffled, target ^ mask]
    return row


def observation(row):
    """Release only the measured public view, the paid site and four bits."""
    zero, public, j = row["zero"], row["public"], row["q"]
    if len(zero) != 64:
        raise ValueError("Expected 64 paired counts")
    view = visible([256 - n if public >> k & 1 else n for k, n in enumerate(zero[:48])])
    bits = [vote(buyer(zero, face)(j)) for face in row["faces"]]
    if view != public or len(bits) != len(ARMS) or None in bits or bits[0] != bits[3]:
        raise ValueError("Invalid Rule Recall coupling")
    return [view, j, bits]
