from unittest.mock import patch

import pytest

from _lib.experiments import compass
from _tools import compass_files as replay


def test_reviewed_format_and_integer_key_order():
    assert replay.verify() == 10
    data = compass.Files(replay.ROOT).load("verify227.json")
    assert compass.encoded(data) != replay.verification_bytes(data)
    data["gate"]["clean"]["counts"]["42"] = 1
    with pytest.raises(ValueError, match="gate counts"):
        replay.verification_bytes(data)


def test_file_protocol_is_exclusive_and_byte_exact(tmp_path):
    with patch.object(compass.Files, "_git", side_effect=[b"0" * 40, b""]):
        files = compass.Files(tmp_path)
    raw = compass.encoded({"z": 2, "a": 1})
    assert raw == b'{\n  "a": 1,\n  "z": 2\n}\n'
    with pytest.raises(ValueError):
        files.save("result", raw)
    files.save("result", raw, write=True)
    files.save("result", raw)
    with pytest.raises(FileExistsError):
        files.save("result", b"other", write=True)
    with pytest.raises(ValueError):
        files.save("result", raw.rstrip())
    for name in ("../result", "/result"):
        with pytest.raises(ValueError):
            files.save(name, raw, write=True)
    (tmp_path / "alias").symlink_to(tmp_path / "result")
    with pytest.raises(ValueError):
        files.save("alias", raw)
    with patch.object(compass.Files, "_git", return_value=b"wrong"):
        with pytest.raises(ValueError, match="Changed input"):
            files.load("result")
    assert (tmp_path / "result").read_bytes() == raw


def test_reject_bad_inputs_before_work():
    with pytest.raises(ValueError):
        compass.encoded({"key": float("nan")})
    with pytest.raises(ValueError):
        compass.encoded({1: "x", "1": "y"})
    assert compass.mode(["--write"]) and not compass.mode(["--check"])
    for args in ([], ["--write", "--check"], ["--w"]):
        with pytest.raises(SystemExit):
            compass.mode(args)
    files = compass.Files(replay.ROOT)
    with pytest.raises(ValueError):
        files.verify({"peel227.py": "0" * 64})
    with pytest.raises(ValueError):
        files.pins("peel227.py", "peel227.py")
