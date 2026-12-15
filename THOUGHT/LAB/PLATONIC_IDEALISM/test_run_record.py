"""No model imports, service calls or persistent test fixtures."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from platonic_run import RunRecord, _digest


class RunTests(unittest.TestCase):
    def test_envelope(self):
        record = RunRecord(__file__)
        local = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc123"))
        model = [SimpleNamespace(auto_model=local)]
        self.assertIs(record.load(lambda name: model, "local"), model)
        self.assertEqual(record.service("service"), "service")
        record.inputs["words"] = ["dog", "道"]
        record.parameter("width", 2)
        for seed in (7, 8, 7):
            self.assertEqual(record.seed(seed), seed)
        result = {"answers": [1, 2]}
        with patch("platonic_run.version", return_value="1"), patch.object(Path, "open", mock_open()) as output:
            record.write("new.json", result)
        output.assert_called_once_with("x", encoding="utf-8")
        data = json.loads(output().write.call_args.args[0])
        info = data.pop("_provenance")
        self.assertEqual(data, result)
        self.assertEqual(info["inputs"], record.inputs)
        self.assertNotEqual(info["ordered_inputs_sha256"], _digest({"words": ["道", "dog"]}))
        self.assertEqual(info["numpy_seed_counts"], {"7": 2, "8": 1})
        self.assertEqual(info["models"]["local"]["revision"], "abc123")
        self.assertIsNone(info["models"]["service"]["revision"])
        self.assertEqual(info["parameters"], {"width": 2})
        self.assertEqual(info["git_commit_at_start"], record.commit)

    def test_no_partial_file_on_invalid_payload(self):
        record = RunRecord(__file__)
        with patch("platonic_run.version", return_value="1"), patch.object(Path, "open") as output:
            with self.assertRaises(TypeError):
                record.write("bad.json", {"bad": object()})
            with self.assertRaises(ValueError):
                record.write("bad.json", {"_provenance": {}})
            output.assert_not_called()

    def test_short_vector_refused(self):
        from masking_sweep import evaluate_masks
        pair = SimpleNamespace(procrustes_residual=0, encode_a_to_b=lambda *_: [0, 1])
        with self.assertRaisesRegex(ValueError, "Requested k=4"):
            evaluate_masks(pair, 4, "a", ["a"], None, None, RunRecord(__file__),
                           levels=[0.0], trials=1)


if __name__ == "__main__":
    unittest.main()
