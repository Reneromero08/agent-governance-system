"""Exact and synthetic convention tests. These do not consume an experimental case."""
import unittest

import numpy as np

from .diary import audit
from .independent import verify
from .receiver import compile_receiver, receive_density
from .simulator import BELL, check, literal, stream, public_code


class ReceiverTests(unittest.TestCase):
    def test_original_and_repair(self):
        result = audit()
        self.assertEqual([r["bell"] for r in result["rows"].values()], [.5, .5, 1., 1.])

    def test_unknowns(self):
        code = public_code("fixture only", 5, 0)
        probe = np.array([[1.], [1j]])/np.sqrt(2)
        expected, oracle = verify(code)
        self.assertLess(expected["check"], 1e-8)
        for mode in ("qr", "schmidt", "polar", "dense"):
            prog = compile_receiver(code, mode)
            answer = literal(code, prog, [probe])
            score = check(answer, [probe])
            self.assertLess(score["error"], 1e-8)
            field = "polar" if mode == "polar" else "optimized"
            self.assertAlmostEqual(score["bell"], expected[field])
            if mode != "polar":
                np.testing.assert_allclose(answer[0][0], oracle, atol=1e-9)
            if mode != "dense":
                other = stream(code, prog, [probe])
                for pair, target in zip(answer, other, strict=True):
                    np.testing.assert_allclose(pair[0], target[0], atol=1e-12)

    def test_rejected_weight_is_not_postselected(self):
        code = public_code("fixture only", 3, 1)
        prog = compile_receiver(code, "qr")
        v = np.linalg.svd(prog.maps[0], full_matrices=True)[2][-1].conj()
        y, rejected = receive_density(prog, np.outer(v, v.conj()))
        self.assertAlmostEqual(rejected, 1.)
        np.testing.assert_allclose(y, np.eye(2)/2, atol=1e-12)
        # A completely wrong receiver still returns a normalized channel.
        other = public_code("fixture only", 3, 2)
        first = literal(other, prog, [])
        second = stream(other, prog, [])
        self.assertGreater(first[0][1].trace().real, .01)
        self.assertLess(check(second, [], True)["error"], 1e-9)
        np.testing.assert_allclose(first[0][0], second[0][0], atol=1e-12)

    def test_boundary(self):
        p = compile_receiver(public_code("fixture only", 3, 2), "qr")
        for x in (BELL.ravel(), np.eye(32), np.eye(8)):
            with self.assertRaises(ValueError):
                receive_density(p, x)


if __name__ == "__main__":
    unittest.main()
