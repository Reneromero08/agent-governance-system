"""Release inventory checks with ordinary files and a simulated index."""

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from CAPABILITY.PRIMITIVES import release_sealer as seal
from CAPABILITY.PRIMITIVES.release_manifest import ReleaseManifest, VerificationStatus as Status
from CAPABILITY.TOOLS.catalytic import verify_release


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


@pytest.mark.parametrize("change,expected", [
    ("none", Status.PASS),
    ("extra", Status.EXTRA_FILE),
    ("missing", Status.MISSING_FILE),
    ("different blob", Status.TAMPERED_FILE),
    ("wrong gitlink", Status.TAMPERED_FILE),
    ("wrong name", Status.MANIFEST_CORRUPTED),
    ("excluded", Status.MANIFEST_CORRUPTED),
    ("missing signature", Status.SIGNATURE_NOT_FOUND),
    ("untrusted key", Status.INVALID_SIGNATURE),
    ("missing object", Status.MANIFEST_CORRUPTED),
])
def test_exact_tag_inventory(tmp_path, inventory, change, expected):
    entries, manifest = inventory
    entries = dict(entries)
    oid = "c" * 40
    if change in {"wrong name", "excluded"}:
        manifest = ReleaseManifest("now", manifest.files, version="2.0.0",
                                   release_version="v2" if change == "wrong name" else "v1",
                                   excluded_prefixes=["excluded/"] if change == "excluded" else [])
    private, public = seal.generate_keypair()
    key = tmp_path / "fixture.pub"
    key.write_text((seal.generate_keypair()[1] if change == "untrusted key" else public).hex())
    signature = seal.sign_proof(manifest.to_dict(), private)
    docs = {
        seal.MANIFEST_FILENAME: manifest.to_json().encode(),
        seal.SIGNATURE_FILENAME: json.dumps(signature.to_dict()).encode(),
    }
    for name, data in docs.items():
        if change == "missing signature" and name == seal.SIGNATURE_FILENAME:
            continue
        entries[f"{seal.RELEASES_DIR}/v1/{name}"] = ("100644", blob(data))
    payload = b"edited" if change == "different blob" else b"real"
    entries["∞.md"] = "100644", blob(payload)
    if change == "extra":
        entries["unexpected"] = entries["∞.md"]
    if change == "missing":
        entries.pop("link")
    if change == "wrong gitlink":
        entries["sub"] = "160000", "b" * 40

    def read_object(args, *, cwd):
        assert cwd == tmp_path and "--no-replace-objects" in args
        if "ls-tree" in args:
            assert oid + "^{commit}" in args
            if change == "missing object":
                raise subprocess.CalledProcessError(128, args)
            return b"".join(
                f"{mode} {'commit' if mode == '160000' else 'blob'} {sha}\t{path}\0".encode()
                for path, (mode, sha) in entries.items()
            )
        assert args[-3:-1] == ["cat-file", "blob"]
        return {blob(data): data for data in docs.values()}[args[-1]]

    # The checkout, index and seal files on disk do not describe the outgoing tag.
    (tmp_path / "∞.md").write_bytes(b"unrelated local edit")
    with patch.object(seal, "_index", side_effect=AssertionError("read local index")), \
            patch.object(seal.subprocess, "check_output", side_effect=read_object), \
            patch.object(seal.subprocess, "Popen") as popen:
        batch = popen.return_value.__enter__.return_value
        batch.returncode = 0
        batch.stdin = io.BytesIO()
        batch.stdout = io.BytesIO(b"".join(
            f"{blob(data)} blob {len(data)}\n".encode() + data + b"\n"
            for data in (b"folder", payload)
        ))
        receipt = seal.verify_seal(tmp_path, "v1", key, git_object=oid)
        assert receipt.status == expected, receipt.message
        if change == "none":
            assert receipt.verified_files == 3
            assert batch.stdin.getvalue() == f"{blob(b'folder')}\n{blob(payload)}\n".encode()


def test_object_verification_requires_a_trusted_key_and_full_oid(tmp_path, monkeypatch, capsys):
    receipt = seal.verify_seal(tmp_path, "v1", git_object="a" * 40)
    assert receipt.status == Status.INVALID_SIGNATURE
    key = tmp_path / "fixture.pub"
    key.write_text(seal.generate_keypair()[1].hex())
    monkeypatch.setattr(sys, "argv", [
        "verify_release", "--repo-dir", str(tmp_path), "--version", "v1", "--pubkey", str(key),
        "--git-object", "HEAD", "--require-complete", "--json",
    ])
    assert verify_release.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["passed"] and "full Git object ID" in report["message"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX Git hook")
@pytest.mark.parametrize("reject", [False, True])
def test_pre_push_verifies_each_outgoing_version_tag(tmp_path, reject):
    hook = Path(__file__).resolve().parents[3] / ".githooks/pre-push"
    # Exercise the real ref loop without running Git, a gate, or a push.
    python = tmp_path / "python3"
    python.write_text(
        '#!/bin/sh\n'
        'case "$1" in\n'
        '  --version) exit 0 ;;\n'
        '  -m) echo "VERIFY $*"; test "$REJECT" = no ;;\n'
        '  */lab_scope.py) echo EMPTY ;;\n'
        '  *) exit 99 ;;\n'
        'esac\n', encoding="utf-8",
    )
    python.chmod(0o700)
    a, b, zero = "a" * 40, "b" * 40, "0" * 40
    updates = (
        f"refs/heads/main {a} refs/heads/main {b}\n"
        f"refs/tags/other {b} refs/tags/other {zero}\n"
        f"(delete) {zero} refs/tags/v1 {a}\n"
        f"refs/tags/local {a} refs/tags/vNext {zero}\n"
        f"refs/tags/v2 {b} refs/tags/v2 {zero}\n"
    )
    run = subprocess.run(
        ["sh", str(hook), "origin"], input=updates, text=True, capture_output=True,
        cwd=tmp_path, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
                           "REJECT": "yes" if reject else "no"},
    )
    assert run.returncode == (1 if reject else 0), run.stdout + run.stderr
    checks = [line.split() for line in run.stdout.splitlines() if line.startswith("VERIFY ")]
    assert len(checks) == (1 if reject else 2)
    for cmd, (tag, oid) in zip(checks, [("vNext", a), ("v2", b)]):
        assert cmd[1:3] == ["-m", "CAPABILITY.TOOLS.catalytic.verify_release"]
        assert cmd[cmd.index("--version") + 1] == tag
        assert cmd[cmd.index("--git-object") + 1] == oid
        assert "--require-complete" in cmd
        assert cmd[cmd.index("--pubkey") + 1] == "LAW/CONTRACTS/_keys/release.pub"
