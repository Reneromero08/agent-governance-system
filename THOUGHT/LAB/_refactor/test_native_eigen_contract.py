"""Compare the reusable CPU model with the unmodified FORMULA Q12 reference."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
Q12 = LAB / "FORMULA/baselines/v2_2/q12_phase_transitions/train_q12.py"


def module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class EigenContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hashlib.sha256(Q12.read_bytes()).hexdigest() != (
                "eed9f09909fd4b212639b66e8d46fe544a62317db4054c867637445bc27df4f5"):
            raise ValueError("Review the Q12 baseline before changing its reference hash")
        cls.docs = SimpleNamespace(load_dataset=lambda *a, **k: [
            {"text": "one two three four one one two"}, {"text": "four five six seven"}])
        with patch.dict(sys.modules, datasets=cls.docs), patch.object(torch, "manual_seed"):
            cls.original = module("q12", Q12)
        cls.before = torch.get_rng_state()
        with patch.dict(sys.modules, datasets=None):
            cls.api = module("eigen", LAB / "EIGEN_HOLO/eigen_buddy/native_eigen.py")
            cls.shared = sys.modules["_lib.native_eigen"]
        cls.after = torch.get_rng_state()

    def test_compatibility_names_and_caller_seed(self):
        self.assertTrue(torch.equal(self.before, self.after))
        for key in ("ComplexEmbed", "NativeAttention", "PhaseRot", "NativeEigen", "load"):
            self.assertIs(getattr(self.api, key), getattr(self.shared, key))

    def test_tokenization_and_windows(self):
        with patch.dict(sys.modules, datasets=self.docs):
            self.assertEqual(self.api.load(7, 4, 5), self.original.load(7, 4, 5))

    def test_cpu_predictions_and_gradients(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        for width, layers in ((2, 2), (4, 1)):
            torch.random.default_generator.manual_seed(123)
            old = self.original.NativeEigen(16, width, layers)
            torch.random.default_generator.manual_seed(123)
            new = self.api.NativeEigen(16, width, layers)
            for key, value in old.state_dict().items():
                self.assertTrue(torch.equal(new.state_dict()[key], value), key)
            new.load_state_dict(old.state_dict(), strict=True)
            x = torch.tensor([[1, 3, 5, 0], [0, 2, 3, 4]])
            a, b = old(x), new(x)
            self.assertTrue(torch.equal(a, b))
            a.square().sum().backward()
            b.square().sum().backward()
            for k, p in new.named_parameters():
                self.assertTrue(torch.equal(p.grad, old.get_parameter(k).grad), k)
            for u, v in zip(old.get_embedding_weights(), new.get_embedding_weights()):
                self.assertTrue(torch.equal(u, v))


if __name__ == "__main__":
    unittest.main()
