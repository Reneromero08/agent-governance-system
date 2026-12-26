import json
from unittest.mock import patch

import pytest

from _lib.evidence import compass as c
from _tools import compass_records as replay


def test_memory_and_reports_match_original_bytes():
    assert replay.verify() == 9


def test_reject_wrong_pin_producer_and_inconsistent_resealed_record():
    kind = "compass.test"
    data = {"pairs": [4, 5], "flag": True}
    step = c.transition({}, data, "calibrate", 0)
    raw = c.envelope(kind, data, [step], "measurement")
    assert c.open_record(raw, c.digest(raw), kind) == data
    for pin, producer in [("0" * 64, kind), (c.digest(raw), "other")]:
        with pytest.raises(ValueError):
            c.open_record(raw, pin, producer)
    for field in ("pre_hash", "post_hash", "closure_law"):
        obj = json.loads(raw)
        obj["restoration"][field] = "0" * 64
        changed = c.pack(c.schema.seal_holo_object(obj))
        with pytest.raises(ValueError):
            c.open_record(changed, c.digest(changed), kind)
    with pytest.raises(ValueError, match="Unbound"):
        c.envelope(kind, {"pairs": []}, [step], "measurement")
    duplicate = raw.replace(b'{"carrier":', b'{"carrier":null,"carrier":')
    assert raw != duplicate
    with pytest.raises(ValueError):
        c.open_record(duplicate, c.digest(duplicate), kind)


def test_memory_is_bound_to_name_and_never_overwrites(tmp_path):
    with patch.object(c.Files, "_git", side_effect=[b"0" * 40, b""]):
        m = c.Memory(tmp_path)
    pin = m.seal("sample.holo", {"order": [1, 2]}, write=True)
    with pytest.raises(FileExistsError):
        m.seal("sample.holo", {"order": [2, 1]}, write=True)
    with pytest.raises(ValueError):
        m.seal("sample.holo", {"order": [2, 1]})
    raw = (tmp_path / "sample.holo").read_bytes()
    assert c.digest(raw) == pin
    with pytest.raises(ValueError):
        c.open_record(raw, pin, "compass.memory.other.holo")
