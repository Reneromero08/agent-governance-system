from hashlib import sha256
from pathlib import Path

import pytest

from _lib.evidence import files


@pytest.mark.parametrize("payload", [b"", b"hello", b"a" * (2**20 + 17)], ids=["empty", "small", "multi"])
def test_digest_and_pin(tmp_path, payload, monkeypatch):
    p = tmp_path / "sample.bin"
    p.write_bytes(payload)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("unbounded read"))
    digest = sha256(payload).hexdigest()
    assert files.sha256_file(p) == files.sha256_file(p, expected=digest) == digest
    with pytest.raises(ValueError, match="Changed input"):
        files.sha256_file(p, expected="0" * 64)


def test_refuse_directory_and_redirect(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        files.sha256_file(tmp_path)
    p = tmp_path / "file.bin"
    p.write_bytes(b"ok")
    original = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, **kw: tmp_path if self == p else original(self, **kw))
    with pytest.raises(ValueError, match="redirect"):
        files.sha256_file(p)


def test_change_before_open_is_not_a_receipt(tmp_path, monkeypatch):
    p = tmp_path / "changing.bin"
    p.write_bytes(b"before")
    original = files._regular
    def changing(path):
        stamp = original(path)
        if path == p:
            with p.open("ab") as stream:
                stream.write(b"more")
        return stamp
    monkeypatch.setattr(files, "_regular", changing)
    with pytest.raises(ValueError, match="Replaced"):
        files.sha256_file(p)


def test_append_during_read_invalidates_even_an_expected_digest(tmp_path, monkeypatch):
    path = tmp_path / "midread"
    path.write_bytes(b"a")
    digest = sha256()

    class Changing:
        def update(self, data):
            digest.update(data)
            if data == b"a":
                with path.open("ab") as stream:
                    stream.write(b"b")

        def hexdigest(self):
            return digest.hexdigest()

    monkeypatch.setattr(files, "sha256", Changing)
    with pytest.raises(ValueError, match="Changed while hashing"):
        files.sha256_file(path, expected=sha256(b"ab").hexdigest())
