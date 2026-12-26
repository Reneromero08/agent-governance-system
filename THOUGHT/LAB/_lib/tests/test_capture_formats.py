"""Exact byte checks on independent original examples and synthetic first captures."""
from pathlib import Path

import pytest

from _lib.experiments import checked_bytes, decode, measurements
from _tools import adapter_links

ROOT = Path(__file__).resolve().parents[2] / adapter_links.COMPASS
BANK = "self_expanding_compass/beyond_calibration/"
CASES = [
    ("bank", BANK + "scores.json", "4ada0b08d097dad9b306802a556f6d3ac9b0a5868b49f9ad93e0dfa92297e10f"),
    ("raw", BANK + "model.holo", "3c2dfe95bd6f239e66b5777391c76c11300ec04ba77833d6c5775f687a8ed1ab"),
    ("raw", "studies/phase/active_cadence/policies.jsonl", "b19eb828b921f589eae653ea054db7d035182ff60e41132125ce12ba2a5a25b9"),
    ("cadence", "studies/phase/active_cadence/deadlines.json", "3cb6c4ed2c59a06bc56d1c7bf543b5ea5ff3f2e3f042d9fe515bdae6903b5680"),
    ("picard", "automorphic_instruments/picard_clock/trial.json",
     "50415b86436732e16ed90d232554538aaaa78a8c6ce3b17c3cd17dc6ebae484b"),
]


@pytest.mark.parametrize("style,path,pin", CASES)
def test_archived_formats(style, path, pin):
    raw = checked_bytes(ROOT / path, pin)
    value = raw if style == "raw" else decode(raw)
    assert measurements.record(ROOT, path, value, style=style) == pin
    with pytest.raises(ValueError):
        measurements.verify(raw + b" ", value, style=style)


@pytest.mark.parametrize("style,path,data,expected", [
    ("bank", "fit.json", {"z": 1, "a": False}, b'{"a":false,"z":1}\n'),
    ("cadence", "run.json", {"z": 1, "a": False}, b'{\n  "a": false,\n  "z": 1\n}\n'),
    ("raw", "run.holo", b"\x00payload", b"\x00payload"),
    ("raw", "x.jsonl", b'{"v":0}\n{"v":1}\n', b'{"v":0}\n{"v":1}\n'),
])
def test_exclusive_formats(tmp_path, style, path, data, expected):
    def call(check):
        return measurements.record(tmp_path, path, data, style=style, check=check)
    with pytest.raises(ValueError):
        call(True)
    assert call(False) == call(True)
    with pytest.raises(FileExistsError):
        call(False)
    assert (tmp_path / path).read_bytes() == expected


@pytest.mark.parametrize("name, value", [
    ("p.json", b"{}"), ("x.jsonl", b'{"x":2,"x":3}\n'), ("x.jsonl", b"1"),
    ("x.jsonl", b"NaN\n"), ("x.jsonl", b"\n"), ("x.holo", {}), ("../x.holo", b"x"),
])
def test_reject_before_creation(tmp_path, name, value):
    with pytest.raises(ValueError):
        measurements.record(tmp_path, name, value, style="raw", check=False)
    assert not list(tmp_path.iterdir())
