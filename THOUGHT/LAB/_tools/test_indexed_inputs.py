"""Test immutable inputs, coverage and protocol errors without a checkout."""
from hashlib import sha256
from io import BytesIO

import pytest

from _tools import indexed_inputs as inputs
from _tools.test_gate_inputs import batch, listing, oid


def test_git_frame_rejects_reordering_corruption_and_truncation():
    data = b"line\n\x00new"
    good = batch(data)
    assert inputs.read_one(BytesIO(good), oid(data)) == data
    for broken in (batch(b"different"), good[:-2], good.replace(b"line", b"lost"),
                   good.replace(b"blob", b"tree"), good.replace(b"blob 9", b"blob 09")):
        with pytest.raises(ValueError):
            inputs.read_one(BytesIO(broken), oid(data))


def test_only_optional_history_tolerates_missing_files():
    rev = "c" * 40
    issues = []
    assert not list(inputs.stream(rev, {"gone"}, issues, listing=lambda *_: b""))
    assert issues == []
    assert not list(inputs.stream(rev, {"gone"}, issues, {}, listing=lambda *_: b""))
    assert issues == ["gone"]
    with pytest.raises(ValueError):
        inputs.verified(rev, {}, {"gone"}, listing=lambda *_: b"")
    raw = listing({"x": b"one", "y": b"two"}, staged=False)
    for broken in (raw[:-1], raw * 2, raw.replace(b"100644", b"120000")):
        with pytest.raises(ValueError):
            inputs.objects(rev, ["x"], listing=lambda *_: broken)
    with pytest.raises(ValueError, match="differs"):
        inputs.objects(rev, ["x"], registry="r", listing=lambda *_: raw)
    for bad in ("../outside", "/outside", "x\nother", "x/./y"):
        with pytest.raises(ValueError):
            inputs.objects(rev, [bad], listing=lambda *_: pytest.fail("unexpected read"))


def test_live_objects_match_all_three_identities():
    rev = inputs._listing("rev-parse", "HEAD").decode().strip()
    name = "_lib/experiments/blind.py"
    data = (inputs.LAB / name).read_bytes()
    pin = {name: sha256(data).hexdigest()}
    assert inputs.verified(rev, pin, [name], pins=pin) == {name: data}
    with pytest.raises(ValueError, match="changed"):
        inputs.verified(rev, pin, [name], pins={})
    with pytest.raises(ValueError, match="Unverified"):
        inputs.verified(rev, {name: "0" * 64}, [name])


def test_graph_scan_requires_matching_bytes_even_for_a_single_path():
    from _tools import lab_inventory

    rev = inputs._listing("rev-parse", "HEAD").decode().strip()
    name = "_lib/experiments/blind.py"
    pin = sha256((inputs.LAB / name).read_bytes()).hexdigest()
    issues = []
    pattern = "def grouped_heldout"
    assert [p for p, _ in lab_inventory._sources(rev, {name: pin}, pattern, issues, name)] == [name]
    assert issues == []
    assert not list(lab_inventory._sources(rev, {name: "bad"}, pattern, issues, name))
    assert issues == [name]
