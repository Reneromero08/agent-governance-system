"""QCAT complex Haar draws. Keep the caller's RNG and wave-specific arithmetic."""
import math
from numbers import Integral

import numpy as np


def _shape(rows, cols, rng):
    if (not isinstance(rng, np.random.Generator)
            or any(isinstance(n, bool) or not isinstance(n, Integral) for n in (rows, cols))
            or not 0 < cols <= rows):
        raise ValueError("Expected a Generator and 0 < input dimension <= output dimension")
    return int(rows), int(cols)


def _phases(diag):
    # Waves 5-8 use unit phase at and below the cutoff. Avoid evaluating 0 / 0.
    magnitude = np.abs(diag)
    return np.divide(diag, magnitude, where=magnitude > 1e-15, out=np.ones_like(diag))


def haar_isometry(d_out, d_in, rng):
    """Waves 5-8. Real block first, imaginary block second, unscaled QR."""
    shape = _shape(d_out, d_in, rng)
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    q, r = np.linalg.qr(z)
    return q * _phases(np.diag(r))[None, :]


def haar_unitary(d, rng):
    """Waves 6-8 use the square case of the same convention."""
    return haar_isometry(d, d, rng)


def wave4_isometry(rng, d_out, d_in):
    """Original RNG-first interface and normal draws. No small-diagonal fallback."""
    shape = _shape(d_out, d_in, rng)
    z = rng.normal(size=shape) + 1.0j * rng.normal(size=shape)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    if np.any(diag == 0):
        raise ValueError("Undefined phase for a singular Wave 4 draw")
    return q * (diag / np.abs(diag))[None, :]


def wave9_unitary(d, rng):
    """Wave 9 scales the input before QR and uses a zero-only denominator guard."""
    shape = _shape(d, d, rng)
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phase = diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0)
    return q * phase[None, :]
