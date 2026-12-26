"""One direct teacher fit. All losses refer to the actual returned factor."""
import numpy as np


def fit_anchor(anchor, teacher, base, *, ridge=0.0, rank=None):
    """Fit anchor @ (base + delta) to teacher, with optional ridge on delta.

    One call fits ONE layer. Keep each returned factor separately. The anchor
    can also be a matrix of observed student features. No orthogonality or
    containment assumption. Return the updated factor in the original dtype.
    """
    a, y, b = (np.asarray(x) for x in (anchor, teacher, base))
    if any(x.ndim != 2 or not x.size or x.dtype.kind != 'f' or
           not np.isfinite(x).all() for x in (a, y, b)):
        raise ValueError("expected finite floating point matrices")
    if (a.shape[0], b.shape[1]) != y.shape or a.shape[1] != b.shape[0]:
        raise ValueError("anchor, target and factor dimensions disagree")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("invalid ridge")
    dtype = b.dtype
    a, y, b = (np.asarray(x, dtype=np.float64) for x in (a, y, b))
    before = a @ b - y
    x, error = a, -before
    if ridge:
        x = np.vstack((x, np.sqrt(ridge) * np.eye(b.shape[0])))
        error = np.vstack((error, np.zeros_like(b)))
    delta = np.linalg.lstsq(x, error, rcond=None)[0]
    if rank is not None:
        if type(rank) is not int or not 1 <= rank <= min(b.shape):
            raise ValueError("invalid update rank")
        u, s, vh = np.linalg.svd(delta, full_matrices=False)
        delta = (u[:, :rank] * s[:rank]) @ vh[:rank]
    out = (b + delta).astype(dtype)
    report = {"before_mse": float(np.mean(before**2)),
              "after_mse": float(np.mean((a @ out - y)**2))}
    if not np.isfinite(list(report.values())).all():
        raise ArithmeticError("nonfinite calibration")
    return out, report
