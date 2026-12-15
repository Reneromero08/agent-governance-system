"""Release inventory checks with ordinary files and a simulated index."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from CAPABILITY.PRIMITIVES import release_sealer as seal
from CAPABILITY.PRIMITIVES.release_manifest import ReleaseManifest, VerificationStatus as Status


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def test_index_preserves_git_names():
    names = ["∞.md", "tab\tand\nnewline", " leading and trailing "]
    raw = b"".join(b"100644 " + b"a" * 40 + b" 0\t" + name.encode() + b"\0" for name in names)
    with patch.object(seal.subprocess, "check_output", side_effect=[b".", raw]) as command:
        assert seal.get_tracked_files(Path(".")) == sorted(names)
        assert "-z" in command.call_args.args[0]
    with patch.object(seal.subprocess, "check_output", side_effect=[b".", raw.replace(b" 0\t", b" 2\t")]):
        with pytest.raises(ValueError, match="unmerged"):
            seal.get_tracked_files(Path("."))


def test_exclude_only_own_seal_and_declared_prefixes(tmp_path, monkeypatch):
    paths = ["x/RELEASE_MANIFEST.json", "private/path", "other"]
    names = [seal.MANIFEST_FILENAME, seal.SIGNATURE_FILENAME]
    paths.extend(f"{seal.RELEASES_DIR}/{v}/{n}" for v in ("v0", "v1") for n in names)
    monkeypatch.setattr(seal, "_index", lambda root: dict.fromkeys(paths, ("100644", "a" * 40)))
    items = seal._inventory(tmp_path, "v1", ["private/"])
    assert set(items) == set(paths[:-2]) - {"private/path"}


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    (tmp_path / "∞.md").write_bytes(b"real")
    (tmp_path / "folder").mkdir()
    (tmp_path / "link").symlink_to("folder", target_is_directory=True)
    entries = {"∞.md": ("100644", blob(b"real")), "link": ("120000", blob(b"folder")),
               "sub": ("160000", "a" * 40)}
    monkeypatch.setattr(seal, "_index", lambda root: dict(entries))
    manifest = ReleaseManifest("now", [seal._entry(tmp_path, k, *v) for k, v in entries.items()],
                               version="2.0.0", release_version="v1")
    return entries, manifest


def test_inventory_round_trip(tmp_path, inventory):
    entries, manifest = inventory
    restored = ReleaseManifest.from_dict(json.loads(manifest.to_json()))
    assert seal._verify_inventory(tmp_path, "v1", restored).verified_files == 3
    assert next(f for f in restored.files if f.path == "sub").gitlink == "a" * 40
    assert next(f for f in restored.files if f.path == "link").sha256 == hashlib.sha256(b"folder").hexdigest()
    entries["extra"] = entries["link"]
    assert seal._verify_inventory(tmp_path, "v1", restored).status == Status.EXTRA_FILE
    entries.pop("extra")
    entries.pop("link")
    assert seal._verify_inventory(tmp_path, "v1", restored).status == Status.MISSING_FILE


@pytest.mark.parametrize("name,changed", [
    ("sub", ("160000", "f" * 40)), ("link", ("120000", blob(b"elsewhere"))),
    ("∞.md", ("100755", blob(b"real"))), ("link", ("100644", blob(b"folder"))),
])
def test_index_change_fails(tmp_path, inventory, name, changed):
    entries, manifest = inventory
    entries[name] = changed
    result = seal._verify_inventory(tmp_path, "v1", manifest)
    assert result.status == Status.TAMPERED_FILE and result.failed_path == name


def test_missing_and_unstaged(tmp_path, inventory, monkeypatch):
    entries, manifest = inventory
    with pytest.raises(FileNotFoundError):
        seal._entry(tmp_path, "missing", "100644", blob(b""))
    (tmp_path / "∞.md").write_bytes(b"fake")
    monkeypatch.setattr(seal.subprocess, "check_output", lambda *a, **kw: blob(b"fake").encode())
    check = seal._verify_inventory(tmp_path, "v1", manifest)
    assert check.status == Status.TAMPERED_FILE and check.expected_hash != check.actual_hash
    with pytest.raises(ValueError, match="working tree"):
        seal._entry(tmp_path, "∞.md", *entries["∞.md"])


def test_normalized_filter_input(tmp_path, monkeypatch):
    (tmp_path / "lines").write_bytes(b"a\r\n")
    with patch.object(seal.subprocess, "check_output", side_effect=[blob(b"a\n").encode(), b"a\n"]):
        entry = seal._entry(tmp_path, "lines", "100644", blob(b"a\n"))
    assert (entry.size, entry.sha256) == (2, hashlib.sha256(b"a\n").hexdigest())


def test_historical_manifest_format_is_stable():
    root = Path(__file__).resolve().parents[3]
    data = json.loads(seal.get_manifest_path(root, "v3.9.0").read_text(encoding="utf-8"))
    assert ReleaseManifest.from_dict(data).to_dict() == data
    assert seal.verify_seal(root, "v3.9.0", root / "LAW/CONTRACTS/_keys/release.pub",
                            require_complete=True).status == Status.MANIFEST_CORRUPTED


def test_signed_inventory_catches_additions_and_declared_exclusions(tmp_path, inventory):
    entries, _ = inventory
    private, public = seal.generate_keypair()
    # Use the real signing and verification primitives with in-memory test keys.
    key = tmp_path / "fixture"
    key.touch()
    with patch.object(seal, "get_git_commit", return_value="c" * 40), \
            patch.object(seal, "load_public_key_file", return_value=private):
        seal.seal_repo(tmp_path, key, "v1")
        seal.seal_repo(tmp_path, key, "partial", exclude_patterns=["sub"])
    with patch.object(seal, "load_public_key_file", return_value=public):
        assert seal.verify_seal(tmp_path, "v1", key, require_complete=True).passed
        assert seal.verify_seal(tmp_path, "partial", key).passed
        assert not seal.verify_seal(tmp_path, "partial", key, require_complete=True).passed
        with patch.object(seal, "get_release_dir", return_value=seal.get_release_dir(tmp_path, "v1")):
            assert not seal.verify_seal(tmp_path, "other", key, require_complete=True).passed
        entries["unexpected"] = entries["link"]
        assert seal.verify_seal(tmp_path, "v1", key).status == Status.EXTRA_FILE
