"""A fixed, query-free decoder can produce nonlinear agreement margins."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


def outside_span(z, scores):
    # Separate designs per image slot. The question bank changes with slot.
    errors = []
    for x, y in zip(z.transpose(1, 0, 2), scores.transpose(1, 0, 2), strict=True):
        design = np.column_stack([x, np.ones(len(x))])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        errors.append(y - design @ coef)
    return np.linalg.norm(errors) / np.linalg.norm(scores)


def main(root):
    asset = root / "lab/neo-infinity-compact-179-read.npz"
    if sha256(asset.read_bytes()).hexdigest() != "7ac27cd9034b53483e0f97b009273e8cde2bd09397107aec7b9d7eb433f1436c":
        raise ValueError("unrecognized compact archive")
    with np.load(asset, allow_pickle=False) as receipt:
        z = receipt["z"].reshape(128, 8, 16)
    sys.path.insert(0, str(root / "tools/qwen35-small-probe/qtape/holo/decision"))
    import engine
    scores = engine.margins(z)[..., 0, :]
    # Independent check of the identity orientation and the sign agreement rule.
    dots = (z[..., None, :] * engine.Q).sum(-1)
    a, b = dots[..., 48:64], dots[..., 64:]
    if np.any(a == 0) or np.any(b == 0):
        raise ValueError("inspect ties")
    pairs = np.sign(a)*np.sign(b)*np.minimum(abs(a), abs(b))
    np.testing.assert_allclose(scores, np.concatenate([dots[..., :48], pairs], axis=-1),
                               atol=1e-11, rtol=1e-12)
    planes = outside_span(z, scores[..., :48])
    agreements = outside_span(z, scores[..., 48:])
    print("relative Frobenius residuals", "planes", planes, "agreements", agreements)
    if not planes < 1e-11 < agreements:
        raise ValueError("expected contrast missing")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
