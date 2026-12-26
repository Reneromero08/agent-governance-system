import pytest

from _tools import behavior_replay as replay
from _tools.lab_drift import LAB, git


def test_read_only_visible_reversal():
    head = git("rev-parse", "HEAD").decode().strip()
    rows = list(replay.links(head, replay.PINS))
    assert {r["target"] for r in rows} == {replay.RECORD, replay.SLABS}
    for row in rows:
        a, b = row["effects"].values()
        assert a["repaired"] == ("19",) and not a["regressed"]
        assert b["regressed"] == ("26",) and not b["repaired"]
    for p in replay.PINS:
        with pytest.raises(ValueError, match="changed"):
            list(replay.links(head, {**replay.PINS, p: "a"*64}))


def test_changed_direction_mask_and_failed_row_are_detected():
    record, report = [replay.decode((LAB / p).read_bytes()) for p in (replay.RECORD, replay.SLABS)]
    issued = replay._case(record, "cases")["issued"]
    masks = issued["outcomes"]["learn"]["paid"]
    issued["responses"][masks[42]] = 1 << 20
    with pytest.raises(ValueError, match="failed rows"):
        replay.check(record, report)
    masks[42], masks[52] = masks[52], masks[42]
    with pytest.raises(ValueError, match="Intervention"):
        replay.check(record, report)
