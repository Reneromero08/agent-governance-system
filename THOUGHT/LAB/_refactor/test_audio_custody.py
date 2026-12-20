import json

import pytest

from _refactor import audio_custody as audio


def test_original_records_do_not_imply_independent_order_proof():
    result = audio.verify()
    assert result["original_order_and_scope"] == "not independently verified"
    assert result["ordered_inputs"] == 472
    assert len(result["cited_objects"]) == 2
    assert not result["backup_checked"]


@pytest.mark.parametrize("name", audio.PINS)
def test_changed_bytes_rejected(name):
    files = {n: (audio.PACKAGE / n).read_bytes() for n in audio.PINS}
    files[name] += b" "
    with pytest.raises(ValueError, match="Changed record"):
        audio.check_records(files)


def test_reordered_inputs_rejected_even_with_revised_file_pin(monkeypatch):
    files = {n: (audio.PACKAGE / n).read_bytes() for n in audio.PINS}
    name = "PROSPECTIVE_RAW_RESULTS.json"
    raw = json.loads(files[name])
    raw["records"].reverse()
    files[name] = json.dumps(raw).encode()
    monkeypatch.setitem(audio.PINS, name, audio.sha256(files[name]).hexdigest())
    with pytest.raises(ValueError, match="Input order"):
        audio.check_records(files)
