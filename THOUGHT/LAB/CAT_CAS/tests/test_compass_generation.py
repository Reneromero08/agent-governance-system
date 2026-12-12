"""FRAME: calibration. Exercise the real passive source without replaying every split."""
from hashlib import sha256
from itertools import islice
import json

import pytest

from CAT_CAS._lib import compass_generation as gen
from CAT_CAS._lib.compass_measurements import COMPASS, disk
from CAT_CAS._lib.compass_panels import mapped_row
from CAT_CAS._lib.compass_replay import journal
from CAT_CAS.tools import check_compass_generation as check


def source():
    return gen._Source(*next(gen._templates(disk)), 900_000_000)


def test_entire_first_sensor_including_packet_hashes_and_phase_tape():
    sensor = source()
    path = COMPASS / "prior_revision"
    records = disk(path / "records.jsonl").splitlines()
    for s in range(16):
        zero, one = sensor.sample(s)
        assert zero == json.loads(records[s])["zero"]
        assert one == [256 - z for z in zero]
    expected = json.loads(disk(path / "results.json"))["restoration"]["sample"]
    assert sensor.receipt(gen._phase_receipt()) == expected
    with pytest.raises(ValueError, match="Repeated"):
        sensor.sample(0)
    with pytest.raises(ValueError, match="out-of-range"):
        sensor.sample(990)


def test_generation_reads_only_pinned_inputs_and_honors_stream_order():
    opened, keys = [], set()

    def read(path):
        opened.append(path)
        return disk(path)

    batch = gen.generate([800, 801], 2_100_000_000, mapped_row, read=read, used_keys=keys)
    assert opened == list(gen.TEMPLATES)
    assert len(batch.receipts) == 96
    assert len({id(log["phase"]) for log in batch.receipts}) == 96
    assert len(keys) == batch.totals["keys"] == 96 * 7
    assert batch.totals["packet_bytes"] == batch.totals["reads"] == 96 * 2 * 64 * 256 * 2
    recorded = disk(COMPASS / "online_map/records.jsonl")
    assert journal(batch.rows()) == b"".join(islice(recorded.splitlines(keepends=True), 192))
    for shift in (0, 40):  # loan vs. loan, then loan vs. first event
        with pytest.raises(ValueError, match="Overlapping"):
            gen.generate([802], 2_100_000_000 + shift, mapped_row, used_keys=keys)
        assert len(keys) == 96 * 7


@pytest.mark.parametrize("path", gen.TEMPLATES)
def test_rejects_changed_input_before_acquisition(path):
    def drift(p):
        return disk(p) + (b" " if p == path else b"")

    with pytest.raises(ValueError, match="Changed Compass template"):
        gen.generate([0], 0, check.prior, read=drift)


@pytest.mark.parametrize("streams", [[], [1, 1], [True], [-1], range(991)])
def test_rejects_invalid_stream_keys(streams):
    with pytest.raises(ValueError, match="Invalid streams"):
        gen.generate(streams, 0, check.prior, read=lambda p: pytest.fail("read before validation"))


@pytest.mark.parametrize("damaged", ["banks", "loan"])
def test_refuses_unrestored_receipts(damaged):
    sensor = source()
    if damaged == "banks":
        sensor.banks[1] ^= 1
    else:
        sensor.post.update(b"drift")
    with pytest.raises(ValueError, match="Unrestored"):
        sensor.receipt(gen._phase_receipt())


@pytest.mark.parametrize("a,b,reason", [(0, 255, "Pairing"), (128, 128, "votes"), (150, 106, "votes")])
def test_invalid_observations_never_reach_builder(monkeypatch, a, b, reason):
    monkeypatch.setattr(gen._Source, "sample", lambda self, pos: ([a] * 64, [b] * 64))
    keys = set()
    with pytest.raises(ValueError, match=reason):
        gen.generate([0], 0, lambda *args: pytest.fail("issued invalid panel"), used_keys=keys)
    assert not keys


def test_check_pins_expected_journal_and_rejects_tampered_receipts(monkeypatch):
    # Keep the sensor count intact but reduce the expensive generation to one stream.
    name = "online_map"
    report, digest, _, seed, factory = check.CASES[name]
    assert sha256(disk(COMPASS / report)).hexdigest() == digest
    monkeypatch.setitem(check.CASES, name, (report, digest, [800], seed, factory))
    with pytest.raises(ValueError, match="Restoration mismatch"):
        check.check(name)
