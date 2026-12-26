import json
from pathlib import Path
import unittest
from unittest.mock import mock_open, patch

from _lib.experiment_json import check_result, record


class ExperimentJSON(unittest.TestCase):
    def test_capture_is_exclusive_and_matches_picard_encoding(self):
        value = {"z": [2, True], "a": "r\u00e9el"}
        with patch.object(Path, "open", mock_open()) as create:
            record("example.json", value, check=False)
            create.assert_called_once_with("xb")
            create().write.assert_called_once_with(b'{"z":[2,true],"a":"r\\u00e9el"}\n')
        with patch.object(Path, "open", side_effect=FileExistsError), self.assertRaises(FileExistsError):
            record("existing.json", value, check=False)

    def test_check_never_creates_and_distinguishes_types(self):
        with patch.object(Path, "read_bytes", return_value=b'{"b":true,"a":2}'), patch.object(Path, "open") as create:
            record("example.json", {"a": 2, "b": True})
            for item in ({"b": 1, "a": 2}, {"b": True, "a": 2.0}, {"a": 2}):
                with self.assertRaisesRegex(ValueError, "example.json"):
                    record("example.json", item)
            create.assert_not_called()

    def test_fail_before_capture(self):
        with patch.object(Path, "open") as create, self.assertRaises(ValueError):
            record("invalid.json", float("inf"), check=False)
        create.assert_not_called()
        with self.assertRaises(ValueError):
            check_result("rows", [1, 2], [2, 1])

    def test_historical_bytes(self):
        instruments = Path(__file__).resolve().parents[2] / "CAT_CAS/active/birth_of_a_compass/automorphic_instruments"
        for rel in ("picard_clock/trial.json", "picard_mixture/direct.json", "picard_mixture/results.json"):
            data = (instruments / rel).read_bytes()
            with patch.object(Path, "open", mock_open()) as create:
                record("sample.json", json.loads(data), check=False)
                create().write.assert_called_once_with(data)
