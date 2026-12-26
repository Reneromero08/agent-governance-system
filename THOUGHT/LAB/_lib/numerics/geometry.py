"""Geometry classification features and sample covariance spectra for new studies."""
import math
import random


def gen_transforms(n=200, n_pts=8, *, rng=None, generator=None):
    """Return Q17's six features and labels in the original Python and Torch draw order.

    Pass a random.Random and a CPU torch.Generator to isolate both random streams.
    Omitting them retains the original process-global streams.
    """
    import torch

    rng = random if rng is None else rng
    features, labels = [], []
    for _ in range(n):
        label = rng.randint(0, 3)
        x = torch.randn(n_pts, generator=generator, device="cpu") * 2.0
        y = torch.randn(n_pts, generator=generator, device="cpu") * 2.0
        theta = rng.random() * 2 * math.pi
        if label in (0, 1):
            c, s = math.cos(theta), math.sin(theta)
            if label == 0:
                u, v = x*c - y*s, x*s + y*c
            else:
                u, v = x*c + y*s, x*s - y*c
        elif label == 2:
            scale = 0.2 + rng.random() * 3.0
            u, v = x*scale, y*scale
        else:
            shear = rng.random() * 2 - 1
            u, v = x + shear*y, y
        ratio = torch.complex(u, v) / (torch.complex(x, y) + 1e-8)
        angle, magnitude = torch.angle(ratio), torch.abs(ratio)
        real, imag = torch.cos(angle), torch.sin(angle)
        features.append(torch.stack([real.mean(), imag.mean(), real.std(), imag.std(),
                                     magnitude.mean(), magnitude.std()]))
        labels.append(label)
    return torch.stack(features), torch.tensor(labels, device="cpu")


def get_eigenspectrum(embeddings):
    """Descending sample covariance eigenvalues with the legacy 1e-10 floor.

    The floor is part of these studies. Do not use this to count exact zero modes.
    """
    import numpy as np

    centered = embeddings - embeddings.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(np.cov(centered.T))
    return np.maximum(np.sort(eigenvalues)[::-1], 1e-10)
