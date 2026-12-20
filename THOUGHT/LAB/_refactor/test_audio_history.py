"""Verify custody failure modes without a mounted archive or study execution."""
import hashlib
import os
from pathlib import Path

import pytest

from _refactor import audio_history as history, audio_custody as custody


def test_bundle_requires_matching_receipt_and_bytes(tmp_path, monkeypatch):
    folder = tmp_path / history.BATCH
    folder.mkdir(parents=True)
    pins = []
    for name in ["audio.bundle", "ARCHIVE_MANIFEST.md", "inventory.tsv"]:
        (folder / name).write_bytes(name.encode())
        pins.append(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n")
    receipt = tmp_path / "receipt"
    monkeypatch.setattr(history, "RECEIPT", receipt)
    receipt.write_text("".join(pins))
    sums = folder / "SHA256SUMS"
    sums.write_bytes(receipt.read_bytes())
    history.check_bundle(tmp_path)
    (folder / "audio.bundle").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed recovery member"):
        history.check_bundle(tmp_path)
    sums.write_text("")
    with pytest.raises(ValueError, match="receipt mismatch"):
        history.check_bundle(tmp_path)


@pytest.mark.parametrize("fault", ["none", "parent", "early", "scope", "seal", "tree", "bytes"])
def test_order_and_scope(tmp_path, monkeypatch, fault):
    old = "old/"
    sealed = ["PROSPECTIVE_RAW_RESULTS.json", "PROSPECTIVE_RAW_SEAL.json", "ARCHITECTURE.md"]
    sealed += [f"doc{i}" for i in range(7)]
    final = sealed + ["adjudicator.py"] + [f"other{i}" for i in range(13)]
    for name in final:
        (tmp_path / name).write_bytes(b"file")

    def fake(objects, command, *args):
        if command == "show":
            if fault == "parent":
                return b"wrong"
            return (history.SEAL if args[-1] == history.FINAL else history.SECOND_SEAL).encode()
        if command == "merge-base":
            return b""
        if command == "rev-parse":
            return b"other" if fault == "tree" and args[-1].startswith(history.SECOND_FINAL) else b"same"
        if command == "cat-file":
            return b"bad" if fault == "bytes" else b"file"
        if command == "diff":
            names = sealed if history.SEAL in args else final
            extra = b"outside\0" if fault == "scope" else b""
            return extra + "".join(old + n + "\0" for n in names).encode()
        assert command == "ls-tree"
        if history.START in args:
            return b""
        early = history.SEAL in args
        names = list(sealed if early else final)
        if early and fault == "early":
            names[-1] = "adjudicator.py"
        changes = {"ARCHITECTURE.md"}
        if fault == "seal":
            changes.add("PROSPECTIVE_RAW_RESULTS.json")
        return "".join(f"100644 blob {int(early and n in changes)}\t{old}{n}\0" for n in names).encode()

    monkeypatch.setattr(history, "run_git", fake)
    args = tmp_path, tmp_path, old, (history.START, history.SEAL)
    if fault == "none":
        assert history.verify(*args)["final_files"] == 24
    else:
        with pytest.raises(ValueError):
            history.verify(*args)


@pytest.mark.skipif(not os.getenv("D02_TEST_OBJECTS"), reason="requires recovered D02 bundle")
def test_recovered_objects():
    result = custody.verify(history_objects=Path(os.environ["D02_TEST_OBJECTS"]))
    assert result["history"]["consolidated_trees_match"]
    assert result["history"]["final_files"] == 24
