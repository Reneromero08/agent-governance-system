"""CPU-only regression probes. No checkpoints or text prompts."""
import importlib
import unittest

import numpy as np
import torch

from EIGEN_HOLO.holo.analytic import fit_anchor
from EIGEN_HOLO.eigen_buddy.cybernetic_truth._components import PhaseAdapter128


class TeacherPaths(unittest.TestCase):
    def test_outside_span_is_measured(self):
        # An orthogonal target component cannot be written into the anchor.
        for module in ("CAT_CAS.4_holographic.33_mera_compression",
                       "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"):
            fit = importlib.import_module(module + ".16_auto_tune").fit_anchor
            a = np.array([[1.], [0.]])
            result, loss = fit(a, np.array([[3.], [4.]]), np.zeros((1, 1)))
            self.assertEqual(result.item(), 3.)
            self.assertEqual(loss, {"before_mse": 12.5, "after_mse": 8.})

    def test_published_factor_only(self):
        a = np.diag([2., 3.])
        y = np.diag([9.001, 3.])
        for k in (1, 2):
            f, loss = fit_anchor(a, y, np.zeros((2, 2), dtype=np.float16), rank=k)
            self.assertEqual(loss["after_mse"], np.mean((a @ f - y)**2))
            self.assertGreater(loss["after_mse"], 0.)
        with self.assertRaises(ValueError):
            fit_anchor(a, y * np.nan, a)

    def test_activation_is_live_and_reloads(self):
        for dtype in (torch.float32, torch.bfloat16):
            layer = PhaseAdapter128(3, 2).to(dtype=dtype)
            x = torch.eye(3, dtype=dtype)
            self.assertEqual(layer(x).count_nonzero().item(), 0)
            vh = torch.eye(3)[:2]
            layer.observe_modes(vh, torch.ones(2))
            self.assertEqual(layer(x).count_nonzero().item(), 0)
            for _ in range(256):
                layer.observe_modes(vh, torch.tensor([2., .1]))
            y = layer(x)
            self.assertTrue(y.isfinite().all() and y[0, 0] > 0 and y[1, 1] < 0)
            self.assertEqual(y[2].count_nonzero().item(), 0)
            clone = PhaseAdapter128(3, 2).to(dtype=dtype)
            clone.load_state_dict(layer.state_dict())
            self.assertTrue(torch.equal(clone(x), y))
            with self.assertRaises(ValueError):
                layer.observe_modes(vh.flip(0), torch.ones(2))
