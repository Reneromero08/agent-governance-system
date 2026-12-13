"""Rational proposals for the rounded CAT_CAS EH-05 and EH-15 observations.

CostPoints.lean independently checks the logarithm brackets and the rounding
inequalities on the actual inputs. If an interval straddles a rounding boundary
we cannot certify that result at this precision.
"""
from __future__ import annotations

import math
from fractions import Fraction

Point = dict[str, Fraction]
PointResult = tuple[Point, tuple[Fraction, ...]]
CostResult = PointResult


def _ln_bounds(m: Fraction) -> tuple[Fraction, Fraction]:
    """Enclose ln(m) by summing 2 atanh(z) and bounding its positive tail."""
    if not 1 <= m <= 2:
        raise ValueError("logarithm requires a reduced argument in [1, 2]")
    z = (m - 1) / (m + 1)
    term = 2 * z
    total = Fraction(0)
    for d in range(1, 32, 2):
        total += term / d
        term *= z * z
    return total, total + 2 * term


LN2_LO, LN2_HI = _ln_bounds(Fraction(2))
_KB = Fraction(1380649, 10**29)


def energy_ledger(src: Point) -> CostResult:
    """Round the ideal reset cost upward to eight significant digits, in joules."""
    bits, temp = src["erased_bits"], src["bath_temp_K"]
    if bits < 0 or temp <= 0:
        raise ValueError("expected nonnegative erasure and positive temperature")
    factor = _KB * temp * bits
    heat, places = Fraction(0), 0
    if factor:
        lower, upper = factor * LN2_LO, factor * LN2_HI
        # All permitted energies are below one joule. Scale to eight digits.
        places = len(str(upper.denominator)) - len(str(upper.numerator)) + 7
        if upper * 10**places < 10**7:
            places += 1
        unit = Fraction(1, 10**places)
        heat = math.ceil(upper / unit) * unit
        if heat - unit >= lower:
            raise ValueError("ambiguous energy rounding at the current log precision")
    return {"Q_diss_J": heat, "delta_F_J": heat}, (Fraction(places),)


def memory_cost(src: Point) -> CostResult:
    """Bound sqrt(V/log2(V)) and reproduce the experiment's two-decimal output."""
    volume, query = src["bulk_bits_V"], src["query_bits"]
    if volume < 1000 or volume > 10**12 or query <= 0:
        raise ValueError("invalid workload for the memory cost model")
    exponent = volume.numerator.bit_length() - volume.denominator.bit_length()
    if volume < 2**exponent:
        exponent -= 1
    lo, hi = _ln_bounds(volume / 2**exponent)
    log_lo = exponent + lo / LN2_HI
    log_hi = exponent + hi / LN2_LO
    # Work in hundredths with integer square roots. Check both open
    # half-unit boundaries to exclude ties and ambiguous rounding.
    floor = math.isqrt((10000 * volume) // log_hi)
    if (2 * floor + 1)**2 * log_hi < 40000 * volume:
        floor += 1
    ratio = Fraction(floor, 100)
    half = Fraction(1, 200)
    if not (ratio - half)**2 * log_hi < volume < (ratio + half)**2 * log_lo:
        raise ValueError("ambiguous clean-space rounding at the current log precision")
    return {"I_ready_bits": Fraction(1), "clean_space_ratio": ratio}, (Fraction(exponent), volume / query)
