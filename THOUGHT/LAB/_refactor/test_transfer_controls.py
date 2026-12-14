"""Small independent controls for the Q36 and Q15 comparisons in CONNECTIONS.md."""
import cmath
from fractions import Fraction
import unittest


class TransferControls(unittest.TestCase):
    def test_divisor_hit_is_not_a_modular_return(self):
        # Q36's circular autocorrelation, evaluated by summation instead of FFT.
        z = [cmath.exp(2j * cmath.pi * pow(2, i, 21) / 21) for i in range(6)]
        peaks = {k: abs(sum(v * z[(j + k) % 6].conjugate() for j, v in enumerate(z)))
                 for k in range(1, 6)}
        lag = max(peaks, key=peaks.get)
        self.assertEqual(lag, 3)
        self.assertGreater(peaks[lag], max(v for k, v in peaks.items() if k != lag) + 0.01)
        order = next(i for i in range(1, 21) if pow(2, i, 21) == 1)
        self.assertEqual(order, 6)
        self.assertEqual(order % lag, 0)
        self.assertEqual(pow(2, lag, 21), 8)
        # A return alone also accepts nonminimal multiples.
        self.assertEqual(pow(2, 2 * order, 21), 1)

    def test_precision_changes_with_units(self):
        # Q15 Test 3 feature on three centered two-dimensional rows.
        rows = [(-1, 0), (0, 0), (1, 0)]

        def precision(scale):
            trace = sum((scale * x) ** 2 for row in rows for x in row) / (len(rows) - 1)
            return 1 / trace

        self.assertEqual(precision(Fraction(1, 2)), 4)
        self.assertEqual(precision(Fraction(1)), 1)
        # Compass weights use ratios within a fixed reply group. The common
        # scale cancels and the mean multiplier under uniform replies is one.
        for weights in ((15, 1, 1, 1), (1, 9, 9, 9)):
            def ratios(scale):
                mass = sum(weights) * scale
                return [Fraction(len(weights) * w * scale, mass) for w in weights]

            self.assertEqual(ratios(1), ratios(2))
            self.assertEqual(sum(ratios(1)), len(weights))
