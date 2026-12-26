"""In-memory Git protocol and gate parity. Never write the real index."""
import hashlib

import pytest

from _tools import gate_inputs as inputs, research_gate as gate
from _tools.test_research_gate import fixture, PLAN, RESULT, DATA


def oid(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()


def batch(data):
    return oid(data) + b" blob %d\n" % len(data) + data + b"\n"


def listing(files, staged=True):
    def row(name, value):
        middle = oid(value) + b" 0" if staged else b"blob " + oid(value)
        return b"100644 " + middle + b"\t" + name.encode() + b"\0"
    return b"".join(row(*pair) for pair in files.items())


def test_exact_names_and_regular_entries_only():
    path = "a b\t[1]\n.py"
    raw = listing({path: b"a"})
    assert inputs.entries(raw, staged=True) == {path: oid(b"a")}
    for broken in (raw[:-1], raw * 2, raw.replace(b"100644", b"120000"),
                   raw.replace(b" 0\t", b" 3\t"), raw.replace(oid(b"a"), b"bad")):
        with pytest.raises(ValueError):
            inputs.entries(broken, staged=True)
    with pytest.raises(ValueError, match="missing"):
        inputs.entries(raw, staged=True, names=["a b"])


def test_integrity_and_framing(monkeypatch):
    data = b"raw\n\0text"
    valid = batch(data)
    idx = {"file": oid(data)}
    for bad in (b"", valid[:-1], valid + b"\n", valid.replace(b"blob", b"tree"),
                valid.replace(b"raw", b"bad"), valid.replace(oid(data), oid(b"x")),
                oid(data) + b" missing\n"):
        monkeypatch.setattr(inputs.subprocess, "check_output", lambda *a, **k: bad)
        with pytest.raises(ValueError):
            inputs.blobs(".", idx)
    def respond(*args, **kwargs):
        assert kwargs["input"] == oid(data) + b"\n"
        return valid
    monkeypatch.setattr(inputs.subprocess, "check_output", respond)
    assert inputs.blobs(".", idx, idx) == {oid(data): data}


@pytest.mark.parametrize("issue", ["none", "modified", "wrong bytes", "missing", "unfrozen",
                                  "unmerged", "race", "new head", "claim", "scope"])
def test_index_replay(monkeypatch, issue):
    records, frozen, files = fixture()
    expected = gate.evaluate(records, frozen, files.__getitem__)
    if issue == "modified":
        records[PLAN] += b" "
    if issue == "wrong bytes":
        files[DATA] += b" "
    if issue == "missing":
        files.clear()
    if issue == "unfrozen":
        frozen.clear()
    if issue == "scope":
        records[RESULT] = records[RESULT].replace(DATA.encode(), b"outside/data")
    pool = {oid(v): v for group in (frozen, records, files) for v in group.values()}
    calls = []

    def git(cmd, *args):
        calls.append(cmd)
        if cmd == "rev-parse":
            return b"b" if issue == "new head" and calls.count(cmd) > 1 else b"a"
        if cmd == "ls-tree":
            return listing(frozen, False)
        if cmd == "ls-files" and args[-1] == gate.REGISTRY:
            return listing(records)
        if cmd == "ls-files":
            assert args[-1] == DATA
            if issue == "race" and calls.count(cmd) > 2:
                return b""
            raw = listing(files)
            return raw.replace(b" 0\t", b" 2\t") if issue == "unmerged" else raw
        if cmd == "diff":
            return b":000000 100644 0 1 A\0x.md\0" if issue == "claim" else b""
        assert cmd == "cat-file"
        return b"promote_candidate"

    monkeypatch.setattr(gate, "git", git)
    monkeypatch.setattr(inputs.subprocess, "check_output",
                        lambda *a, **k: b"".join(batch(pool[x]) for x in k["input"].splitlines()))
    if issue == "none":
        assert gate.audit(True) == (expected, frozen)
        assert calls.count("diff") == 1
    else:
        with pytest.raises(ValueError):
            gate.audit(True)
