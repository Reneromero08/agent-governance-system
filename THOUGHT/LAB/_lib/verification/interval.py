"""Three-way residual decisions for new callers. All comparisons use exact input values."""
from fractions import Fraction
from math import inf, isfinite, nextafter


def _exact(value):
    if type(value) is int or isinstance(value, Fraction):
        return Fraction(value)
    if isinstance(value, float) and isfinite(value):
        return Fraction.from_float(value)
    raise ValueError("Expected a finite float, integer or Fraction")


def _outward(value, direction):
    try:
        rounded = float(value)
    except OverflowError as exc:
        raise OverflowError("No finite binary64 enclosure") from exc
    if (direction > 0 and rounded < value) or (direction < 0 and rounded > value):
        rounded = nextafter(rounded, direction)
    if not isfinite(rounded):
        raise OverflowError("No finite binary64 enclosure")
    return rounded


def certify_interval(measured_y, law_tol, error_bound):
    """Assume |y-x| <= e. Certify |x| <= t only if the entire interval fits.

    Bounds apply to values as supplied. Callers must include upstream rounding
    and transport error in e. Display endpoints enclose the exact interval.
    """
    y = abs(_exact(measured_y))
    t, e = _exact(law_tol), _exact(error_bound)
    if t < 0 or e < 0:
        raise ValueError("Tolerance and error bound must be nonnegative")
    low, high = max(Fraction(0), y - e), y + e
    certified, contradicted = high <= t, low > t
    decision = ("CERTIFY_LAW" if certified else "REJECT_CONTRADICTION" if contradicted
                else "ABSTAIN_COMPATIBLE_UNCERTIFIED")
    return {
        "decision": decision,
        "abs_measured_y": abs(measured_y),
        "law_tol": law_tol,
        "error_bound": error_bound,
        "latent_abs_x_interval": [_outward(low, -inf), _outward(high, inf)],
        "measured_compatible": not contradicted,
        "latent_law_certified": certified,
        "latent_contradiction_certified": contradicted,
        "certification_possible_at_this_resolution": e <= t,
        "source_uniqueness_certified": False,
    }
