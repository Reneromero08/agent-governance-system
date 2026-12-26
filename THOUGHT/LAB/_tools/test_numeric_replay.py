import ast
from hashlib import sha256
import importlib.util
import unittest
from unittest.mock import patch

from _lib import numerics
from _tools import lab_inventory, numeric_replay as replay


class NumericAuditTests(unittest.TestCase):
    def test_readers_and_complex_samplers_have_different_contracts(self):
        names = ["load_weights_bytes", "serialize_weights_bytes", "_sample_q16_complex",
                 "_sample_q16_f64", "weights_bytes_and_sha256", "_popc64_hw", "popc64"]
        tree = ast.parse("\n".join(f"def {name}(): pass" for name in names))
        rows = lab_inventory.functions("a.py", tree, {"a.py": "sha"}, numeric=True)
        self.assertEqual([r["name"] for r in rows], ["_sample_q16_f64", "weights_bytes_and_sha256", "popc64"])

    def test_short_renamed_functions_without_matching_defaults_or_false_twins(self):
        files = {"a.py": "a", "b.py": "b"}
        first = "def old(x, n=2):\n    return x * n\n"
        second = first.replace("old", "new")
        trees = [("a.py", ast.parse(first)), ("b.py", ast.parse(second))]
        rows = lab_inventory.repeated(trees, files)
        self.assertEqual([r["name"] for r in rows], ["old", "new"])
        self.assertEqual(rows[0]["signature"], rows[1]["signature"])
        self.assertEqual(trees[0][1].body[0].name, "old")
        for change in (second.replace("=2", "=3"), second.replace("*", "+"), "@cache\n" + second):
            self.assertEqual(lab_inventory.repeated([trees[0], ("b.py", ast.parse(change))], files), [])
        self.assertFalse(lab_inventory.repeated([trees[0], trees[0]], files))

    def test_catalog_rejects_loss_of_a_leaf_or_imported_scale(self):
        data = replay.sources()
        self.assertEqual(len(replay.functions(data)), 38)
        path, = (p for p in data if p.endswith("/triton_sl4_v49.py"))
        with self.assertRaisesRegex(ValueError, "Q16_SCALE drift"):
            replay.functions({**data, path: b"Q16_SCALE = 1.0"})
        path, = (p for p in data if p.endswith("/wave68_eigen_buddy_v4_crucible.py"))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay.functions({**data, path: b""})
        with patch.object(replay, "PIN", "0" * 64), self.assertRaisesRegex(ValueError, "Changed input"):
            replay.sources()

    def test_wave75_quartile_convention_and_invalid_timings(self):
        self.assertEqual(numerics.timing_summary_ms([50, 20, 10, 30]),
                         {"median_ms": 25, "iqr_ms": 30, "min_ms": 10})
        for bad in ([], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                numerics.timing_summary_ms(bad)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "CPU numeric replay requires torch and numpy")
class NumericParityTests(unittest.TestCase):
    def test_pinned_helpers_and_originals(self):
        self.assertEqual(replay.verify(), replay.EXPECTED)

    def test_q16_halfway_values_and_negative_zero(self):
        import numpy as np
        import torch

        class Input:
            def normal(self, mean, scale, size):
                return np.array([[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]]) / 65536.0

        output = numerics.sample_q16(1, 6, Input(), "cpu")
        self.assertEqual(output.dtype, torch.float64)
        self.assertEqual(output.numpy().tobytes(),
                         (np.array([[-2., -2., -0., 0., 2., 2.]]) / 65536.).tobytes())

    def test_packed_determinants_keep_high_bits_and_caller_storage(self):
        import torch

        a = torch.tensor([-(1 << 63), 7], dtype=torch.int64, device="cpu")
        b = torch.full_like(a, -1)
        zero = torch.zeros_like(a)
        cells = [[zero, b], [a, zero]]
        before = [[x.clone() for x in row] for row in cells]
        self.assertTrue(torch.equal(numerics.det_bitsliced(cells), a))
        self.assertTrue(all(torch.equal(x, y) for row, saved in zip(cells, before)
                            for x, y in zip(row, saved)))
        for bad in ([], [[a, b]], [[a.float()]], [[a, b], [zero, a[:1]]]):
            with self.assertRaises(ValueError):
                numerics.det_bitsliced(bad)

    def test_dense_rank_and_square_only_determinants(self):
        import numpy as np

        self.assertEqual(numerics.gf2_rank([[3, 4, 1], [5, 2, 1]]), 1)
        self.assertEqual(numerics.gf2_det([[1 << 80, 1], [3, 0]]), 1)
        with self.assertRaises(ValueError):
            numerics.gf2_det(np.ones((1, 2), dtype=int))
        with self.assertRaises(TypeError):
            numerics.gf2_rank([[0.1]])

    def test_tensor_hash_is_over_saved_bytes(self):
        import torch

        model = torch.nn.Module()
        model.register_buffer("x", torch.tensor([1.0, 2.0], device="cpu"))
        data, first = numerics.weights_bytes_and_sha256(model)
        self.assertEqual(sha256(data).hexdigest(), first)
        model.x[0] += 1.0
        self.assertNotEqual(numerics.weights_bytes_and_sha256(model)[1], first)
