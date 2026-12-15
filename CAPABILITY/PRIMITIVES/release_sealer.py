#!/usr/bin/env python3
"""
Release Sealer (Crypto Safe - Phase 1)

Tamper-evident sealing system for the AGS repository to defend CCL v1.4
license provisions (Sections 3.6, 3.7, 4.4).

The seal proves "you broke my seal" without preventing access.

Usage:
    from CAPABILITY.PRIMITIVES.release_sealer import seal_repo, verify_seal

    # Seal a repository
    receipt = seal_repo(repo_dir, private_key_path, version)

    # Verify a sealed repository
    result = verify_seal(repo_dir, version, public_key_path)
    if result.passed:
        print("Verification PASSED")
    else:
        print(f"Verification FAILED: {result.status}")

Files created:
    - RELEASE_MANIFEST.json: Manifest of all tracked files with hashes
    - RELEASE_MANIFEST.json.sig: Ed25519 signature of the manifest
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .cas_store import sha256_file
from .release_manifest import (
    FileEntry,
    ReleaseManifest,
    SealReceipt,
    VerificationReceipt,
    VerificationStatus,
)
from .signature import (
    generate_keypair,
    sign_proof,
    verify_signature,
    SignatureBundle,
    save_keypair,
    load_public_key_file,
)


# =============================================================================
# CONSTANTS
# =============================================================================

RELEASES_DIR = "NAVIGATION/PROOFS/RELEASES"
MANIFEST_FILENAME = "RELEASE_MANIFEST.json"
SIGNATURE_FILENAME = "RELEASE_MANIFEST.json.sig"


def get_release_dir(repo_dir: Path, version: str) -> Path:
    """Get the directory for a specific release version."""
    if not version or version in (".", "..") or "/" in version or "\\" in version:
        raise ValueError("release version must be a single directory name")
    return repo_dir / RELEASES_DIR / version


def get_manifest_path(repo_dir: Path, version: str) -> Path:
    """Get the manifest path for a specific release version."""
    return get_release_dir(repo_dir, version) / MANIFEST_FILENAME


def get_signature_path(repo_dir: Path, version: str) -> Path:
    """Get the signature path for a specific release version."""
    return get_release_dir(repo_dir, version) / SIGNATURE_FILENAME


# =============================================================================
# GIT HELPERS
# =============================================================================


def _index(repo_dir: Path) -> dict[str, tuple[str, str]]:
    """Keep Git's actual path spelling, including whitespace and Unicode."""
    root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=repo_dir)
    if Path(os.fsdecode(root.rstrip(b"\n"))).resolve() != repo_dir.resolve():
        raise ValueError("release inventory requires the Git repository root")
    data = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=repo_dir)
    entries = {}
    for record in data.split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, oid, stage = metadata.decode("ascii").split()
        path = raw_path.decode("utf-8")
        if stage != "0" or path in entries:
            raise ValueError(f"unmerged index entry: {path}")
        entries[path] = mode, oid
    return entries


def get_tracked_files(repo_dir: Path) -> list[str]:
    return sorted(_index(repo_dir))


def _inventory(repo_dir: Path, version: str, prefixes: list[str]) -> dict[str, tuple[str, str]]:
    # Only the seal being written is self-referential. Earlier seals are evidence.
    outputs = {f"{RELEASES_DIR}/{version}/{name}" for name in (MANIFEST_FILENAME, SIGNATURE_FILENAME)}
    return {path: item for path, item in _index(repo_dir).items()
            if path not in outputs and not path.startswith(tuple(prefixes))}


def _commit_tree(repo_dir: Path, oid: str) -> dict[str, tuple[str, str]]:
    """Peel the exact object supplied by Git, including annotated tags."""
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", oid):
        raise ValueError("Expected a full Git object ID")
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "ls-tree", "--full-tree", "-rz", oid + "^{commit}"],
        cwd=repo_dir,
    )
    tree = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        metadata, name = record.split(b"\t", 1)
        mode, kind, entry_oid = metadata.decode("ascii").split()
        path = name.decode("utf-8")
        if path in tree or kind != ("commit" if mode == "160000" else "blob"):
            raise ValueError(f"Invalid Git tree entry: {path}")
        tree[path] = mode, entry_oid
    return tree


def _blob_entry(batch: subprocess.Popen, path: str, mode: str, oid: str) -> FileEntry:
    """Stream one blob from a persistent cat-file process, including raw link targets."""
    batch.stdin.write(oid.encode("ascii") + b"\n")
    batch.stdin.flush()
    header = batch.stdout.readline().split()
    if len(header) != 3 or header[:2] != [oid.encode("ascii"), b"blob"]:
        raise ValueError(f"Missing Git blob for {path}")
    remaining = size = int(header[2])
    digest = hashlib.sha256()
    while remaining > 0:
        block = batch.stdout.read(min(remaining, 1024 * 1024))
        if not block:
            raise ValueError(f"Truncated Git blob for {path}")
        digest.update(block)
        remaining -= len(block)
    if batch.stdout.read(1) != b"\n":
        raise ValueError(f"Invalid Git blob terminator for {path}")
    return FileEntry(path, digest.hexdigest(), size, mode)


class _Modified(ValueError):
    def __init__(self, path: str, digest: str):
        super().__init__(f"working tree differs from index: {path}")
        self.digest = digest


def _entry(repo_dir: Path, path: str, mode: str, oid: str, *,
           batch: Optional[subprocess.Popen] = None) -> FileEntry:
    """Hash the committed blob or check the working file against its index entry."""
    if mode == "160000":
        # A submodule checkout is optional. Its contents have a separate trust boundary.
        return FileEntry(path, hashlib.sha256(oid.encode("ascii")).hexdigest(), 0, mode, oid)
    if batch is not None:
        return _blob_entry(batch, path, mode, oid)

    target = repo_dir / path
    if target.parent.resolve() != target.parent:
        raise ValueError(f"symlink in parent of tracked file: {path}")
    if not target.exists() and not target.is_symlink():
        raise FileNotFoundError(path)
    if mode == "120000":
        if not target.is_symlink():
            raise ValueError(f"expected symbolic link: {path}")
        data = os.fsencode(os.readlink(target))
        size = len(data)
    elif mode in ("100644", "100755") and not target.is_symlink() and target.is_file():
        size = target.stat().st_size
    else:
        raise ValueError(f"unexpected tracked file type: {path}")

    # Compute both hashes in one pass. Git's object ID includes a type/length header.
    blob = hashlib.new("sha1" if len(oid) == 40 else "sha256", f"blob {size}\0".encode("ascii"))
    digest = hashlib.sha256()
    if mode == "120000":
        blob.update(data)
        digest.update(data)
    else:
        with target.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                blob.update(block)
                digest.update(block)
    if blob.hexdigest() != oid:
        # Git may have applied clean filters (e.g. CRLF). Accept only the indexed blob.
        if mode == "120000" or subprocess.check_output(
            ["git", "hash-object", "--", path], cwd=repo_dir
        ).strip().decode("ascii") != oid:
            raise _Modified(path, digest.hexdigest())
        normalized = subprocess.check_output(["git", "cat-file", "blob", oid], cwd=repo_dir)
        digest = hashlib.sha256(normalized)
        size = len(normalized)
    return FileEntry(path, digest.hexdigest(), size, mode)


def get_git_commit(repo_dir: Path) -> Optional[str]:
    """
    Get current git commit SHA.

    Returns:
        40-char hex commit SHA, or None if not in a git repo
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return None


def get_git_normalized_hash(repo_dir: Path, rel_path: str, from_working_tree: bool = False) -> Optional[str]:
    """
    Get SHA-256 hash of file content as Git normalizes it.

    Args:
        repo_dir: Repository root
        rel_path: Relative path to file
        from_working_tree: If True, hash the working tree file through git's filters.
                          If False, read from git index (staged content).

    Returns:
        64-char SHA-256 hex hash, or None if file not found
    """
    import hashlib

    if from_working_tree:
        # Hash working tree file through git's filters
        # This catches modifications that haven't been staged
        try:
            result = subprocess.run(
                ["git", "hash-object", "--stdin-paths"],
                cwd=repo_dir,
                input=rel_path.encode(),
                capture_output=True,
                check=True,
            )
            # hash-object returns the git blob hash (SHA-1, 40 chars)
            # We need to get the actual content and SHA-256 it
            blob_sha = result.stdout.decode().strip()

            # Now get the content using the blob hash
            result = subprocess.run(
                ["git", "cat-file", "blob", blob_sha],
                cwd=repo_dir,
                capture_output=True,
                check=True,
            )
            return hashlib.sha256(result.stdout).hexdigest()
        except subprocess.CalledProcessError:
            return None
    else:
        # Read from git index (normalized by git's filters)
        try:
            result = subprocess.run(
                ["git", "show", f":{rel_path}"],
                cwd=repo_dir,
                capture_output=True,
                check=True,
            )
            return hashlib.sha256(result.stdout).hexdigest()
        except subprocess.CalledProcessError:
            return None


# =============================================================================
# SEAL REPOSITORY
# =============================================================================


def seal_repo(
    repo_dir: Path,
    private_key_path: Path,
    version: str,
    *,
    exclude_patterns: Optional[list[str]] = None,
) -> SealReceipt:
    """
    Seal a repository by creating a signed manifest of all tracked files.

    This creates in NAVIGATION/PROOFS/RELEASES/{version}/:
    - RELEASE_MANIFEST.json: Manifest with file hashes
    - RELEASE_MANIFEST.json.sig: Ed25519 signature

    Args:
        repo_dir: Path to the git repository root
        private_key_path: Path to Ed25519 private key file (hex encoded)
        version: Release version (e.g., "v3.9.0")
        exclude_patterns: Optional list of path prefixes to exclude

    Returns:
        SealReceipt with seal details

    Raises:
        FileNotFoundError: If repo_dir or private_key_path don't exist
        subprocess.CalledProcessError: If git commands fail
        ValueError: If no files to seal
    """
    repo_dir = Path(repo_dir).resolve()
    private_key_path = Path(private_key_path).resolve()

    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_dir}")

    if not private_key_path.is_file():
        raise FileNotFoundError(f"Private key not found: {private_key_path}")

    get_release_dir(repo_dir, version)  # Validate before reading any files.
    prefixes = sorted(set(exclude_patterns or []))
    tracked = _inventory(repo_dir, version, prefixes)
    if not tracked:
        raise ValueError("No files to seal after exclusions")
    file_entries = [_entry(repo_dir, path, *item) for path, item in tracked.items()]
    total_bytes = sum(f.size for f in file_entries)
    if tracked != _inventory(repo_dir, version, prefixes):
        raise ValueError("Git index changed while sealing")

    # Get git commit
    git_commit = get_git_commit(repo_dir)

    # Create manifest
    sealed_at = datetime.now(timezone.utc).isoformat()
    manifest = ReleaseManifest(
        sealed_at=sealed_at,
        files=file_entries,
        version="2.0.0",
        release_version=version,
        excluded_prefixes=prefixes,
        git_commit=git_commit,
    )

    # Load private key
    private_key = load_public_key_file(private_key_path)  # Stored as hex

    # Create dict for signing (exclude signature field)
    manifest_dict = manifest.to_dict()

    # Sign the manifest
    signature_bundle = sign_proof(manifest_dict, private_key)

    # Create release directory
    release_dir = get_release_dir(repo_dir, version)
    release_dir.mkdir(parents=True, exist_ok=True)

    # Write manifest
    manifest_path = release_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Write signature
    signature_path = release_dir / SIGNATURE_FILENAME
    signature_path.write_text(
        json.dumps(signature_bundle.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return SealReceipt(
        manifest_path=str(manifest_path),
        signature_path=str(signature_path),
        manifest_hash=manifest.manifest_hash,
        merkle_root=manifest.merkle_root,
        file_count=len(file_entries),
        total_bytes=total_bytes,
        git_commit=git_commit,
        sealed_at=sealed_at,
    )


# =============================================================================
# VERIFY SEAL
# =============================================================================


def verify_seal(
    repo_dir: Path,
    version: str,
    public_key_path: Optional[Path] = None,
    *,
    require_complete: bool = False,
    git_object: Optional[str] = None,
) -> VerificationReceipt:
    """
    Verify a sealed repository.

    Checks:
    1. RELEASE_MANIFEST.json exists in NAVIGATION/PROOFS/RELEASES/{version}/
    2. RELEASE_MANIFEST.json.sig exists
    3. Signature is valid
    4. All files in manifest exist with correct hashes

    Args:
        repo_dir: Path to the git repository root
        version: Release version to verify (e.g., "v3.9.0")
        public_key_path: Path to the hex-encoded Ed25519 public key. Only
                         checkout verification may use the embedded key.
        require_complete: Reject legacy seals and all prefix exclusions.
        git_object: Full commit or tag object ID. Requires a trusted key and
                    a complete v2 seal. Reads the seal and inventory from Git.

    Returns:
        VerificationReceipt with verification result
    """
    repo_dir = Path(repo_dir).resolve()

    manifest_path = get_manifest_path(repo_dir, version)
    signature_path = get_signature_path(repo_dir, version)

    tree = None
    if git_object is not None:
        if public_key_path is None:
            return VerificationReceipt(VerificationStatus.INVALID_SIGNATURE,
                                       "Git object verification requires a trusted public key")
        require_complete = True

    def read_seal_file(path: Path) -> Optional[bytes]:
        if tree is None:
            return path.read_bytes() if path.is_file() else None
        # Only these two files are outside their own signed inventory.
        item = tree.pop(path.relative_to(repo_dir).as_posix(), None)
        if item is None:
            return None
        mode, oid = item
        if mode not in ("100644", "100755"):
            raise ValueError(f"Expected a regular file for {path.name}")
        return subprocess.check_output(
            ["git", "--no-replace-objects", "cat-file", "blob", oid], cwd=repo_dir,
        )

    try:
        if git_object is not None:
            tree = _commit_tree(repo_dir, git_object)
        manifest_data = read_seal_file(manifest_path)
        signature_data = read_seal_file(signature_path)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        return VerificationReceipt(VerificationStatus.MANIFEST_CORRUPTED,
                                   f"Cannot read the release seal: {exc}")

    if manifest_data is None:
        return VerificationReceipt(
            status=VerificationStatus.MANIFEST_NOT_FOUND,
            message=f"Manifest not found for {version}",
        )

    if signature_data is None:
        return VerificationReceipt(
            status=VerificationStatus.SIGNATURE_NOT_FOUND,
            message=f"Signature not found for {version}",
        )

    # Load manifest
    try:
        manifest_dict = json.loads(manifest_data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return VerificationReceipt(
            status=VerificationStatus.MANIFEST_CORRUPTED,
            message=f"Invalid JSON in manifest: {e}",
        )

    if not isinstance(manifest_dict, dict):
        return VerificationReceipt(VerificationStatus.MANIFEST_CORRUPTED, "Expected a JSON object")

    # Load signature
    try:
        signature_dict = json.loads(signature_data.decode("utf-8"))
        signature_bundle = SignatureBundle.from_dict(signature_dict)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        return VerificationReceipt(
            status=VerificationStatus.INVALID_SIGNATURE,
            message=f"Invalid signature format: {e}",
        )

    # Load public key if provided
    public_key = None
    if public_key_path:
        public_key_path = Path(public_key_path).resolve()
        if not public_key_path.is_file():
            return VerificationReceipt(
                status=VerificationStatus.INVALID_SIGNATURE,
                message=f"Public key not found: {public_key_path}",
            )
        try:
            public_key = load_public_key_file(public_key_path)
        except Exception as e:
            return VerificationReceipt(
                status=VerificationStatus.INVALID_SIGNATURE,
                message=f"Failed to load public key: {e}",
            )

    # Verify signature
    if not verify_signature(manifest_dict, signature_bundle, public_key):
        return VerificationReceipt(
            status=VerificationStatus.INVALID_SIGNATURE,
            message="Signature verification failed",
            manifest_hash=manifest_dict.get("manifest_hash"),
        )

    # Parse and validate manifest
    try:
        manifest = ReleaseManifest.from_dict(manifest_dict)
    except (KeyError, TypeError, ValueError) as e:
        return VerificationReceipt(
            status=VerificationStatus.MANIFEST_CORRUPTED,
            message=f"Manifest validation failed: {e}",
        )

    if require_complete and (manifest.version != "2.0.0" or manifest.excluded_prefixes):
        return VerificationReceipt(VerificationStatus.MANIFEST_CORRUPTED,
                                   "Complete verification requires a v2 seal without exclusions")
    if manifest.version == "2.0.0":
        if manifest.release_version != version:
            return VerificationReceipt(VerificationStatus.MANIFEST_CORRUPTED,
                                       "Signed release name does not match the requested version")
        return _verify_inventory(repo_dir, version, manifest, tree=tree)

    # Legacy v1 seals only attest to the listed files.
    verified_count = 0
    for file_entry in manifest.files:
        file_path = repo_dir / file_entry.path

        # Check file exists
        if not file_path.is_file():
            return VerificationReceipt(
                status=VerificationStatus.MISSING_FILE,
                message=f"File missing: {file_entry.path}",
                manifest_hash=manifest.manifest_hash,
                verified_files=verified_count,
                failed_path=file_entry.path,
                expected_hash=file_entry.sha256,
            )

        # Check file hash using working tree content (through git's filters)
        # This detects tampering even if changes aren't staged
        actual_hash = get_git_normalized_hash(repo_dir, file_entry.path, from_working_tree=True)
        if not actual_hash:
            # Fallback to raw hash
            actual_hash = sha256_file(file_path)
        if actual_hash != file_entry.sha256:
            return VerificationReceipt(
                status=VerificationStatus.TAMPERED_FILE,
                message=f"File tampered: {file_entry.path}",
                manifest_hash=manifest.manifest_hash,
                verified_files=verified_count,
                failed_path=file_entry.path,
                expected_hash=file_entry.sha256,
                actual_hash=actual_hash,
            )

        verified_count += 1

    # All checks passed
    return VerificationReceipt(
        status=VerificationStatus.PASS,
        message="Legacy seal verified for listed files only",
        manifest_hash=manifest.manifest_hash,
        verified_files=verified_count,
    )


def _verify_inventory(repo_dir: Path, version: str, manifest: ReleaseManifest, *,
                      tree: Optional[dict[str, tuple[str, str]]] = None) -> VerificationReceipt:
    """Verify coverage before hashing, including missing and unexpected tracked paths."""
    count = 0
    path = None

    def fail(status, message):
        return VerificationReceipt(status, message, manifest.manifest_hash, count, path)

    try:
        tracked = tree if tree is not None else _inventory(repo_dir, version, manifest.excluded_prefixes)
        signed = {entry.path for entry in manifest.files}
        if signed - tracked.keys():
            path = min(signed - tracked.keys())
            return fail(VerificationStatus.MISSING_FILE, f"Missing tracked entry: {path}")
        if tracked.keys() - signed:
            path = min(tracked.keys() - signed)
            return fail(VerificationStatus.EXTRA_FILE, f"Unexpected tracked entry: {path}")
        reader = nullcontext() if tree is None else subprocess.Popen(
            ["git", "--no-replace-objects", "cat-file", "--batch"],
            cwd=repo_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        with reader as batch:
            for expected in manifest.files:
                path = expected.path
                actual = _entry(repo_dir, path, *tracked[path], batch=batch)
                if actual != expected:
                    return VerificationReceipt(VerificationStatus.TAMPERED_FILE,
                                               f"Tracked entry changed: {path}", manifest.manifest_hash,
                                               count, path, expected.sha256, actual.sha256)
                count += 1
        path = None
        if batch is not None and batch.returncode:
            return fail(VerificationStatus.TAMPERED_FILE, "Git failed to read the complete inventory")
        if tree is None and tracked != _inventory(repo_dir, version, manifest.excluded_prefixes):
            return fail(VerificationStatus.TAMPERED_FILE, "Git index changed during verification")
    except _Modified as exc:
        return VerificationReceipt(VerificationStatus.TAMPERED_FILE, str(exc), manifest.manifest_hash,
                                   count, path, expected.sha256, exc.digest)
    except FileNotFoundError as exc:
        return fail(VerificationStatus.MISSING_FILE, f"Missing file: {exc}")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        return fail(VerificationStatus.TAMPERED_FILE, f"Cannot verify tracked entry: {exc}")

    scope = f" except prefixes {manifest.excluded_prefixes}" if manifest.excluded_prefixes else ""
    return VerificationReceipt(VerificationStatus.PASS, f"Tracked inventory verified{scope}",
                               manifest.manifest_hash, count)


# =============================================================================
# CLI SELF-TEST
# =============================================================================


if __name__ == "__main__":
    import tempfile
    import shutil

    print("Release Sealer Self-Test")
    print("=" * 50)

    # Create temp directory for test
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # Initialize git repo
        subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=tmp_path, capture_output=True, check=True
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=tmp_path, capture_output=True, check=True
        )

        # Create some test files
        (tmp_path / "README.md").write_text("# Test\n")
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("print('hello')\n")

        # Add and commit
        subprocess.run(["git", "add", "-A"], cwd=tmp_path, capture_output=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial"],
            cwd=tmp_path, capture_output=True, check=True
        )

        # Generate keypair
        private_key, public_key = generate_keypair()
        key_path = tmp_path / "test.key"
        pub_path = tmp_path / "test.pub"
        save_keypair(private_key, public_key, key_path, pub_path)

        print("\n1. Sealing repository...")
        receipt = seal_repo(tmp_path, key_path, "self-test")
        print(f"   {receipt.compact()}")
        print(f"   Manifest: {receipt.manifest_path}")

        print("\n2. Verifying sealed repository...")
        result = verify_seal(tmp_path, "self-test", pub_path)
        print(f"   {result.compact()}")

        print("\n3. Tampering with a file...")
        (tmp_path / "README.md").write_text("# Tampered\n")

        print("\n4. Verifying after tampering...")
        result = verify_seal(tmp_path, "self-test", pub_path)
        print(f"   {result.compact()}")
        if result.failed_path:
            print(f"   Failed: {result.failed_path}")
            print(f"   Expected: {result.expected_hash[:16]}...")
            print(f"   Actual:   {result.actual_hash[:16]}...")

    print("\n" + "=" * 50)
    print("Self-test complete!")
