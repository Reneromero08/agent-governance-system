"""Role-1 independent zero-modification cold-replay harness for frozen Reader 12.

FRAME: bridge
CONSTRUCTION INPUTS: git repository root from git rev-parse --show-toplevel; pinned commit 0c0f96a5ec79a3bf5e727f0baa280c9f5bd776ab; Reader 12 path THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/self_expanding_compass/learning_what_to_remember/
VERIFICATION INPUTS: pinned commit check; allowed-prefix git archive extraction; pre/post SHA-256 source manifests; isolated Python -I -B certify.twelve and play.py check probes; retention12.holo seal evidence; catalytic tape restore and corruption/omission negative controls
CARRIER: catalytic_tape
GEOMETRY: one pinned-commit git archive projected into fresh disk scratch under CAT_CAS experiments/_scratch; two isolated child processes; byte-exact manifest comparison; reversible catalytic tape self-check
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37j_reader12_cold_replay.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Role-1 Independent Operator cold-replay readiness receipt for frozen Reader 12 at commit 0c0f96a5ec79a3bf5e727f0baa280c9f5bd776ab
BRANCH_STATUS: OPEN
OFF_MOONSHOT: does not assign Role 2 Case Owner and Oracle, does not adapt any finite law, does not modify live source checkout, does not use /tmp or RAM-backed scratch
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence

COMMIT_SHA = "0c0f96a5ec79a3bf5e727f0baa280c9f5bd776ab"
ARCHIVE_TREE_PREFIX = (
    "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/self_expanding_compass"
)
ARCHIVE_LIB_PREFIX = "THOUGHT/LAB/CAT_CAS/_lib"
ARCHIVE_LAB_LIB_PREFIX = "THOUGHT/LAB/_lib"
ARCHIVE_FORMALGEN_PREFIX = "THOUGHT/LAB/FORMALGEN"
ARCHIVE_EIGEN_PREFIX = "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy"
ARCHIVE_APERTURE_PREFIX = (
    "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"
    "neon_compass_aids/aperture_widening"
)
SOURCE_PATH_PREFIX = (
    "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"
    "self_expanding_compass/learning_what_to_remember"
)
ALLOWED_ARCHIVE_PREFIXES = (
    ARCHIVE_TREE_PREFIX,
    ARCHIVE_LIB_PREFIX,
    ARCHIVE_LAB_LIB_PREFIX,
    ARCHIVE_FORMALGEN_PREFIX,
    ARCHIVE_EIGEN_PREFIX,
    ARCHIVE_APERTURE_PREFIX,
)
HARNESS_FILENAME = "compass_wave37j_reader12_cold_replay.py"
RESULTS_FILENAME = "compass_wave37j_reader12_cold_replay_results.json"
SCRATCH_REL_PARTS = ("experiments", "_scratch", "wave37_reader12_cold")
FORBIDDEN_SCRATCH_PREFIXES = ("/tmp", "/dev/shm", "/run/shm")
REFERENCE_CARDS = ("HORMIGUA-20261215021635", "COMPASS-20261215024048")
OVERALL_BUDGET_SECONDS = 360.0
VERIFIED_STDOUT_RE = re.compile(r"\bverified\s+.+?\s+lean_kernel_verified\b")
PROBE_A_MARKER = "__COLD_REPLAY_PROBE_A__"

ASSERTION_KEYS = (
    "catalytic_tape_cycle_passed",
    "repo_root_located",
    "scratch_disk_backed",
    "pinned_commit_exists",
    "git_archive_extracted",
    "only_allowed_prefix_extracted",
    "reader_directory_present",
    "manifest_before_recorded",
    "probe_a_process_ok",
    "probe_a_twelve_returned",
    "probe_b_entry_found",
    "probe_b_process_ok",
    "probe_b_recorded_behavior_verified",
    "probe_b_retention12_holo_present",
    "source_byte_exact_restoration",
)

PROBE_A_BOOTSTRAP = "\n".join(
    [
        "import hashlib, json, os, sys",
        "reader = os.getcwd()",
        "lab_root = os.path.abspath(os.path.join(reader, '..', '..', '..', '..', '..'))",
        "sys.path.insert(0, reader)",
        "sys.path.insert(1, os.path.join(lab_root, 'CAT_CAS'))",
        "sys.path.insert(2, lab_root)",
        "sys.path.insert(3, os.path.join(lab_root, 'FORMALGEN'))",
        "import certify",
        "reader_real = os.path.realpath(reader)",
        "certify_file = getattr(certify, '__file__', '') or ''",
        "certify_real = os.path.realpath(certify_file) if certify_file else ''",
        "inside = False",
        "if certify_real:",
        "    try:",
        "        inside = os.path.commonpath([reader_real, certify_real]) == reader_real",
        "    except ValueError:",
        "        inside = False",
        "def describe(value, depth=0):",
        "    info = {'type': type(value).__name__}",
        "    if isinstance(value, (bytes, bytearray, memoryview)):",
        "        raw = bytes(value)",
        "        info['length'] = len(raw)",
        "        info['sha256'] = hashlib.sha256(raw).hexdigest()",
        "        info['hex_preview'] = raw[:32].hex()",
        "    elif isinstance(value, str):",
        "        raw = value.encode('utf-8', 'backslashreplace')",
        "        info['length'] = len(value)",
        "        info['sha256'] = hashlib.sha256(raw).hexdigest()",
        "        info['preview'] = value[:200]",
        "    elif isinstance(value, (tuple, list)):",
        "        info['length'] = len(value)",
        "        if depth < 3:",
        "            info['items'] = [describe(item, depth + 1) for item in value[:8]]",
        "    elif value is None or isinstance(value, (bool, int, float)):",
        "        info['value'] = value",
        "    else:",
        "        text = repr(value)",
        "        info['repr_preview'] = text[:500]",
        "        info['repr_sha256'] = hashlib.sha256(text.encode('utf-8', 'backslashreplace')).hexdigest()",
        "    return info",
        "twelve = getattr(certify, 'twelve', None)",
        "payload = {'entry_point': 'certify.twelve', 'callable': callable(twelve), 'module_origin': certify_file, 'module_origin_inside_reader': inside}",
        "if callable(twelve):",
        "    result = twelve()",
        "    payload['returned'] = True",
        "    payload['result'] = describe(result)",
        "else:",
        "    payload['returned'] = False",
        "    payload['error'] = 'certify.twelve is missing or not callable'",
        "print('__COLD_REPLAY_PROBE_A__' + json.dumps(payload, sort_keys=True, separators=(',', ':')))",
        "if not callable(twelve):",
        "    raise SystemExit(2)",
    ]
)

PROBE_B_BOOTSTRAP = "\n".join(
    [
        "import os, runpy, sys",
        "reader = os.getcwd()",
        "lab_root = os.path.abspath(os.path.join(reader, '..', '..', '..', '..', '..'))",
        "sys.path.insert(0, reader)",
        "sys.path.insert(1, os.path.join(lab_root, 'CAT_CAS'))",
        "sys.path.insert(2, lab_root)",
        "sys.path.insert(3, os.path.join(lab_root, 'FORMALGEN'))",
        "os.environ['PYTHONPATH'] = os.pathsep.join([reader, os.path.join(lab_root, 'CAT_CAS'), lab_root, os.path.join(lab_root, 'FORMALGEN')])",
        "if len(sys.argv) < 2:",
        "    raise SystemExit('missing target script')",
        "target = sys.argv[1]",
        "target_args = sys.argv[2:]",
        "sys.argv = [target] + target_args",
        "runpy.run_path(os.path.join(reader, target), run_name='__main__')",
    ]
)


class ExtractionError(Exception):
    """Raised when archive extraction violates prefix or path safety."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def decode_bytes(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def _coerce_output_bytes(value: Any) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8", "replace")
    return bytes(value)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        parent_text = os.path.normpath(str(parent))
        common = os.path.commonpath([os.path.normpath(str(path)), parent_text])
    except ValueError:
        return False
    return common == parent_text


def locate_repo_root(script_dir: Path) -> Dict[str, Any]:
    attempts: List[Dict[str, Any]] = []
    candidates: List[Path] = [script_dir]
    try:
        cwd = Path.cwd()
        if cwd != script_dir:
            candidates.append(cwd)
    except OSError:
        pass
    for start in candidates:
        command = ["git", "rev-parse", "--show-toplevel"]
        try:
            proc = subprocess.run(
                command,
                cwd=str(start),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=1.5,
                check=False,
            )
            stdout_text = decode_bytes(proc.stdout).strip()
            stderr_text = decode_bytes(proc.stderr).strip()
            attempt = {
                "cwd": str(start),
                "command": command,
                "exit_code": proc.returncode,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "timed_out": False,
                "error": None,
            }
            attempts.append(attempt)
            if proc.returncode == 0 and stdout_text:
                root = Path(stdout_text).resolve()
                if root.is_dir():
                    return {
                        "ok": True,
                        "root": str(root),
                        "attempts": attempts,
                        "error": None,
                    }
                attempt["error"] = "reported repository root is not a directory"
        except subprocess.TimeoutExpired as exc:
            attempts.append(
                {
                    "cwd": str(start),
                    "command": command,
                    "exit_code": None,
                    "stdout": decode_bytes(_coerce_output_bytes(exc.stdout)),
                    "stderr": decode_bytes(_coerce_output_bytes(exc.stderr)),
                    "timed_out": True,
                    "error": "git rev-parse --show-toplevel timed out",
                }
            )
        except OSError as exc:
            attempts.append(
                {
                    "cwd": str(start),
                    "command": command,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": "",
                    "timed_out": False,
                    "error": str(exc),
                }
            )
    return {
        "ok": False,
        "root": None,
        "attempts": attempts,
        "error": "git rev-parse --show-toplevel did not return a repository root",
    }


def run_git(arguments: Sequence[str], cwd: Path, timeout_seconds: float) -> Dict[str, Any]:
    command = ["git"] + [str(argument) for argument in arguments]
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(0.05, float(timeout_seconds)),
            check=False,
        )
        return {
            "command": command,
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": decode_bytes(proc.stdout),
            "stderr": decode_bytes(proc.stderr),
            "timed_out": False,
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "ok": False,
            "exit_code": None,
            "stdout": decode_bytes(_coerce_output_bytes(exc.stdout)),
            "stderr": decode_bytes(_coerce_output_bytes(exc.stderr)),
            "timed_out": True,
            "error": "git command timed out",
        }
    except OSError as exc:
        return {
            "command": command,
            "ok": False,
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "error": str(exc),
        }


def git_archive_to_file(
    repo_root: Path, archive_path: Path, timeout_seconds: float
) -> Dict[str, Any]:
    command = [
        "git",
        "archive",
        "--format=tar",
        COMMIT_SHA,
        ARCHIVE_TREE_PREFIX,
        ARCHIVE_LIB_PREFIX,
        ARCHIVE_LAB_LIB_PREFIX,
        ARCHIVE_FORMALGEN_PREFIX,
        ARCHIVE_EIGEN_PREFIX,
        ARCHIVE_APERTURE_PREFIX,
    ]
    try:
        with open(archive_path, "xb") as handle:
            proc = subprocess.run(
                command,
                cwd=str(repo_root),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.PIPE,
                timeout=max(0.05, float(timeout_seconds)),
                check=False,
            )
        return {
            "command": command,
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stderr": decode_bytes(proc.stderr),
            "timed_out": False,
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "ok": False,
            "exit_code": None,
            "stderr": decode_bytes(_coerce_output_bytes(exc.stderr)),
            "timed_out": True,
            "error": "git archive timed out",
        }
    except OSError as exc:
        return {
            "command": command,
            "ok": False,
            "exit_code": None,
            "stderr": "",
            "timed_out": False,
            "error": str(exc),
        }


def find_cat_cas_root(repo_root: Path, script_dir: Path) -> Path:
    expected = repo_root / "THOUGHT" / "LAB" / "CAT_CAS"
    if expected.is_dir():
        return expected
    for ancestor in (script_dir,) + tuple(script_dir.parents):
        if ancestor.name == "CAT_CAS" and ancestor.parent.name == "LAB":
            return ancestor
    return expected


def validate_scratch_location(scratch_root: Path, repo_root: Path) -> Dict[str, Any]:
    scratch_real = Path(os.path.realpath(str(scratch_root)))
    repo_real = Path(os.path.realpath(str(repo_root)))
    reasons: List[str] = []
    allowed = True
    if not _is_within(scratch_real, repo_real):
        allowed = False
        reasons.append("scratch root resolves outside repository root")
    for prefix in FORBIDDEN_SCRATCH_PREFIXES:
        if _is_within(scratch_real, Path(prefix)):
            allowed = False
            reasons.append("scratch root resolves under forbidden prefix " + prefix)
    return {
        "requested_path": str(scratch_root),
        "resolved_path": str(scratch_real),
        "repo_root": str(repo_real),
        "forbidden_prefixes": list(FORBIDDEN_SCRATCH_PREFIXES),
        "allowed": allowed,
        "reason": "; ".join(reasons) if reasons else None,
    }


def create_fresh_run_root(scratch_root: Path) -> Path:
    scratch_root.mkdir(parents=True, exist_ok=True)
    if not scratch_root.is_dir():
        raise RuntimeError("scratch root is not a directory: " + str(scratch_root))
    for index in range(1, 10000):
        candidate = scratch_root / ("run_%03d" % index)
        try:
            candidate.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            continue
        return candidate.resolve()
    raise RuntimeError("unable to allocate a fresh scratch run directory")


def _decode_mount_path(value: str) -> str:
    output: List[str] = []
    index = 0
    while index < len(value):
        if value[index] == "\\" and index + 3 < len(value):
            octal = value[index + 1 : index + 4]
            if all(character in "01234567" for character in octal):
                output.append(chr(int(octal, 8)))
                index += 4
                continue
        output.append(value[index])
        index += 1
    return "".join(output)


def detect_ram_backed_fs(path: Path) -> Dict[str, Any]:
    target = os.path.realpath(str(path))
    mounts_path = Path("/proc/mounts")
    if not mounts_path.is_file():
        return {
            "checked": False,
            "path": target,
            "mount_point": None,
            "filesystem_type": None,
            "ram_backed": False,
            "reason": "/proc/mounts unavailable",
        }
    try:
        text = mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "checked": False,
            "path": target,
            "mount_point": None,
            "filesystem_type": None,
            "ram_backed": False,
            "reason": str(exc),
        }
    best_mount = ""
    best_type = ""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point = _decode_mount_path(parts[1])
        filesystem_type = parts[2]
        if mount_point == "/":
            matches = target.startswith("/")
        else:
            matches = target == mount_point or target.startswith(mount_point.rstrip("/") + "/")
        if matches and len(mount_point) >= len(best_mount):
            best_mount = mount_point
            best_type = filesystem_type
    ram_backed = best_type in ("tmpfs", "ramfs", "devtmpfs")
    return {
        "checked": bool(best_mount),
        "path": target,
        "mount_point": best_mount or None,
        "filesystem_type": best_type or None,
        "ram_backed": ram_backed,
        "reason": None,
    }


def _assert_no_symlink_parents(dest: Path, dest_root: Path) -> None:
    root = dest_root.resolve()
    parent = dest.parent
    while parent != root:
        if parent.is_symlink():
            raise ExtractionError("symlink parent in archive path: %s" % parent)
        if parent == parent.parent:
            break
        parent = parent.parent
    if dest.is_symlink():
        raise ExtractionError("refusing to replace symlink: %s" % dest)


def extract_tar_safely(archive_path: Path, dest_root: Path) -> Dict[str, Any]:
    dest_root.mkdir(parents=True, exist_ok=False)
    root_resolved = dest_root.resolve()
    entries: List[Dict[str, Any]] = []
    total_members = 0
    with tarfile.open(str(archive_path), mode="r:") as archive:
        for member in archive.getmembers():
            total_members += 1
            raw_name = member.name
            if (
                not isinstance(raw_name, str)
                or not raw_name
                or "\x00" in raw_name
                or raw_name.startswith("/")
            ):
                raise ExtractionError("unsafe tar member name: %r" % (raw_name,))
            norm = posixpath.normpath(raw_name)
            if norm in ("", ".", "..") or norm.startswith("../"):
                raise ExtractionError("unsafe normalized tar member name: %s" % raw_name)
            parts = PurePosixPath(norm).parts
            if not parts or any(part in ("", ".", "..") for part in parts):
                raise ExtractionError("unsafe tar member components: %s" % raw_name)
            is_under = any(
                norm == pref or norm.startswith(pref + "/")
                for pref in ALLOWED_ARCHIVE_PREFIXES
            )
            is_ancestor_dir = any(
                pref.startswith(norm + "/")
                for pref in ALLOWED_ARCHIVE_PREFIXES
            )
            if not (is_under or is_ancestor_dir):
                raise ExtractionError("tar member outside allowed prefix: %s" % raw_name)
            if is_ancestor_dir and not member.isdir():
                raise ExtractionError("non-directory ancestor tar member: %s" % raw_name)
            dest = dest_root.joinpath(*parts)
            _assert_no_symlink_parents(dest, root_resolved)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                if is_under:
                    mode = member.mode & 0o777
                    entries.append(
                        {
                            "path": norm,
                            "type": "dir",
                            "mode": "0o%03o" % mode,
                        }
                    )
                continue
            if not is_under:
                raise ExtractionError("tar member outside allowed prefix: %s" % raw_name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if member.isreg():
                if dest.exists() or dest.is_symlink():
                    raise ExtractionError("duplicate tar member path: %s" % norm)
                source = archive.extractfile(member)
                if source is None:
                    raise ExtractionError("cannot read tar member: %s" % norm)
                try:
                    with open(dest, "xb") as output:
                        while True:
                            chunk = source.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)
                finally:
                    source.close()
                mode = member.mode & 0o777
                if mode == 0:
                    mode = 0o644
                try:
                    os.chmod(dest, mode)
                except OSError as exc:
                    raise ExtractionError(
                        "cannot chmod extracted file %s: %s" % (norm, exc)
                    )
                entries.append(
                    {
                        "path": norm,
                        "type": "file",
                        "size": member.size,
                        "mode": "0o%03o" % mode,
                    }
                )
            elif member.issym():
                linkname = member.linkname
                if (
                    not isinstance(linkname, str)
                    or not linkname
                    or "\x00" in linkname
                    or linkname.startswith("/")
                ):
                    raise ExtractionError(
                        "unsafe symlink target for %s: %r" % (norm, linkname)
                    )
                candidate = posixpath.normpath(
                    posixpath.join(posixpath.dirname(norm), linkname)
                )
                if (
                    candidate in ("", ".", "..")
                    or candidate.startswith("../")
                    or not any(
                        candidate == pref or candidate.startswith(pref + "/")
                        for pref in ALLOWED_ARCHIVE_PREFIXES
                    )
                ):
                    raise ExtractionError(
                        "symlink escapes allowed prefix: %s -> %s" % (norm, linkname)
                    )
                if dest.exists() or dest.is_symlink():
                    raise ExtractionError("duplicate tar member path: %s" % norm)
                os.symlink(linkname, str(dest))
                entries.append(
                    {
                        "path": norm,
                        "type": "symlink",
                        "target": linkname,
                    }
                )
            else:
                raise ExtractionError("unsupported tar member type: %s" % norm)
    entries.sort(key=lambda item: item["path"])
    return {
        "entries": entries,
        "total_members": total_members,
        "only_allowed_prefix": True,
    }


def scan_source_tree(root: Path) -> Dict[str, Dict[str, Any]]:
    manifest: Dict[str, Dict[str, Any]] = {}
    if not root.is_dir():
        return manifest
    for dirpath, dirnames, filenames in os.walk(
        root, topdown=True, followlinks=False
    ):
        dirnames.sort()
        filenames.sort()
        current = Path(dirpath)
        kept_dirs: List[str] = []
        for directory_name in dirnames:
            path = current / directory_name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = os.readlink(path)
                manifest[relative] = {
                    "type": "symlink",
                    "target": target,
                    "sha256": sha256_bytes(
                        target.encode("utf-8", "surrogateescape")
                    ),
                }
            else:
                try:
                    mode = path.lstat().st_mode & 0o777
                    manifest[relative] = {
                        "type": "dir",
                        "mode": "0o%03o" % mode,
                    }
                except OSError:
                    manifest[relative] = {"type": "dir", "mode": None}
                kept_dirs.append(directory_name)
        dirnames[:] = kept_dirs
        for filename in filenames:
            path = current / filename
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = os.readlink(path)
                manifest[relative] = {
                    "type": "symlink",
                    "target": target,
                    "sha256": sha256_bytes(
                        target.encode("utf-8", "surrogateescape")
                    ),
                }
            elif path.is_file():
                stat_result = path.stat()
                manifest[relative] = {
                    "type": "file",
                    "size": stat_result.st_size,
                    "mode": "0o%03o" % (stat_result.st_mode & 0o777),
                    "sha256": sha256_file(path),
                }
            else:
                try:
                    stat_result = path.lstat()
                    mode_text = "0o%03o" % (stat_result.st_mode & 0o777)
                except OSError:
                    mode_text = None
                manifest[relative] = {
                    "type": "other",
                    "mode": mode_text,
                    "sha256": None,
                }
    return manifest


def compare_manifests(
    before: Dict[str, Dict[str, Any]],
    after: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    changed: List[Dict[str, Any]] = []
    deleted: List[str] = []
    for relative in sorted(before):
        if relative not in after:
            deleted.append(relative)
        elif before[relative] != after[relative]:
            changed.append(
                {
                    "path": relative,
                    "before": before[relative],
                    "after": after[relative],
                }
            )
    added = sorted(relative for relative in after if relative not in before)
    return {
        "unchanged": not changed and not deleted and not added,
        "changed": changed,
        "deleted": deleted,
        "added": added,
        "added_details": {relative: after[relative] for relative in added},
    }


def inspect_self_check_entry(reader_dir: Path) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    try:
        for path in sorted(reader_dir.iterdir(), key=lambda item: item.name):
            try:
                if path.is_symlink():
                    kind = "symlink"
                elif path.is_dir():
                    kind = "dir"
                elif path.is_file():
                    kind = "file"
                else:
                    kind = "other"
            except OSError as exc:
                kind = "error:" + str(exc)
            entries.append({"name": path.name, "kind": kind})
    except OSError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "entries": [],
            "top_level_files": [],
            "candidates": [],
            "selected": None,
        }
    file_names = sorted(
        entry["name"]
        for entry in entries
        if entry.get("kind") in ("file", "symlink")
    )
    candidates: List[Dict[str, Any]] = []
    has_memory_holo = any(
        n.startswith("memory_") and n.endswith(".holo") for n in file_names
    )
    if "certify.py" in file_names and not has_memory_holo:
        certify_path = reader_dir / "certify.py"
        try:
            certify_text = certify_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            certify_text = ""
        if "__main__" in certify_text:
            candidates.append(
                {
                    "script": "certify.py",
                    "args": ["check"],
                    "kind": "frozen_certify_check",
                }
            )
    if "play.py" in file_names:
        candidates.append(
            {
                "script": "play.py",
                "args": ["check"],
                "kind": "documented_play_check",
            }
        )
    for name in ("selfcheck.py", "verify.py", "check.py"):
        if name in file_names:
            args = [] if name == "check.py" else ["check"]
            candidates.append(
                {
                    "script": name,
                    "args": args,
                    "kind": "discovered_" + name,
                }
            )
    selected = candidates[0] if candidates else None
    return {
        "ok": True,
        "error": None,
        "entries": entries,
        "top_level_files": file_names,
        "candidates": candidates,
        "selected": selected,
    }


def _build_clean_env(probe_runtime_dir: Path, repo_root: Path) -> Dict[str, str]:
    home = probe_runtime_dir / "home"
    tmp_dir = probe_runtime_dir / "tmp"
    cache_dir = probe_runtime_dir / "cache"
    pycache_dir = probe_runtime_dir / "pycache"
    for directory in (
        probe_runtime_dir,
        home,
        tmp_dir,
        cache_dir,
        pycache_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    repo_real = Path(os.path.realpath(str(repo_root)))
    raw_path = os.environ.get("PATH", "")
    path_entries: List[str] = []
    for entry in raw_path.split(os.pathsep):
        if not entry or entry == ".":
            continue
        if not os.path.isabs(entry):
            continue
        entry_real = Path(os.path.realpath(entry))
        if _is_within(entry_real, repo_real):
            continue
        if entry not in path_entries:
            path_entries.append(entry)
    if not path_entries:
        path_entries = [
            "/usr/local/sbin",
            "/usr/local/bin",
            "/usr/sbin",
            "/usr/bin",
            "/sbin",
            "/bin",
        ]
    elan_home = os.environ.get("ELAN_HOME") or os.path.join(
        os.environ.get("HOME", ""), ".elan"
    )
    env_out = {
        "PATH": os.pathsep.join(path_entries),
        "HOME": str(home),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "XDG_CACHE_HOME": str(cache_dir),
        "PYTHONPYCACHEPREFIX": str(pycache_dir),
        "COVERAGE_FILE": str(probe_runtime_dir / "coverage.dat"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
    }
    if elan_home and os.path.isdir(elan_home):
        env_out["ELAN_HOME"] = elan_home
    return env_out


def run_isolated_probe(
    name: str,
    reader_dir: Path,
    run_root: Path,
    repo_root: Path,
    inline_code: str,
    target_script: Optional[str],
    target_args: Sequence[str],
    timeout_seconds: float,
) -> Dict[str, Any]:
    probe_runtime = run_root / "runtime" / name
    env: Dict[str, str] = {}
    env_error: Optional[str] = None
    try:
        env = _build_clean_env(probe_runtime, repo_root)
    except OSError as exc:
        env_error = str(exc)
    target_args_list = [str(item) for item in target_args]
    command = [sys.executable, "-I", "-B", "-c", inline_code]
    if target_script is not None:
        command.append(str(target_script))
        command.extend(target_args_list)
    metadata: Dict[str, Any] = {
        "name": name,
        "argv": command,
        "inline_bootstrap_sha256": sha256_bytes(inline_code.encode("ascii")),
        "isolation": {
            "python_executable": sys.executable,
            "flags": ["-I", "-B"],
            "stdin": "DEVNULL",
            "cwd": str(reader_dir),
            "environment": env,
            "harness_files_injected_into_source": False,
        },
        "target_script": target_script,
        "target_args": target_args_list,
        "effective_target_argv": (
            [str(target_script)] + target_args_list
            if target_script is not None
            else None
        ),
        "timed_out": False,
        "exit_code": None,
        "launch_error": None,
        "stdout": "",
        "stderr": "",
        "stdout_bytes": 0,
        "stdout_sha256": sha256_bytes(b""),
        "stderr_bytes": 0,
        "stderr_sha256": sha256_bytes(b""),
        "timeout_enforced": True,
    }
    if env_error is not None:
        metadata["launch_error"] = "clean environment setup failed: " + env_error
        return metadata
    try:
        proc = subprocess.run(
            command,
            cwd=str(reader_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(0.05, float(timeout_seconds)),
            check=False,
        )
        raw_out = proc.stdout if proc.stdout is not None else b""
        raw_err = proc.stderr if proc.stderr is not None else b""
        metadata["exit_code"] = proc.returncode
        metadata["stdout"] = decode_bytes(raw_out)
        metadata["stderr"] = decode_bytes(raw_err)
        metadata["stdout_bytes"] = len(raw_out)
        metadata["stdout_sha256"] = sha256_bytes(raw_out)
        metadata["stderr_bytes"] = len(raw_err)
        metadata["stderr_sha256"] = sha256_bytes(raw_err)
    except subprocess.TimeoutExpired as exc:
        raw_out = _coerce_output_bytes(exc.stdout)
        raw_err = _coerce_output_bytes(exc.stderr)
        metadata["timed_out"] = True
        metadata["stdout"] = decode_bytes(raw_out)
        metadata["stderr"] = decode_bytes(raw_err)
        metadata["stdout_bytes"] = len(raw_out)
        metadata["stdout_sha256"] = sha256_bytes(raw_out)
        metadata["stderr_bytes"] = len(raw_err)
        metadata["stderr_sha256"] = sha256_bytes(raw_err)
        metadata["launch_error"] = "subprocess timed out"
    except OSError as exc:
        raw_err = str(exc).encode("utf-8", "replace")
        metadata["launch_error"] = str(exc)
        metadata["stderr"] = decode_bytes(raw_err)
        metadata["stderr_bytes"] = len(raw_err)
        metadata["stderr_sha256"] = sha256_bytes(raw_err)
    return metadata


def parse_probe_a_marker(stdout_text: str) -> Dict[str, Any]:
    matches = [
        line
        for line in stdout_text.splitlines()
        if line.startswith(PROBE_A_MARKER)
    ]
    if not matches:
        return {
            "marker_found": False,
            "parse_ok": False,
            "payload": None,
            "error": "probe A marker line not found",
        }
    raw_payload = matches[-1][len(PROBE_A_MARKER) :]
    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        return {
            "marker_found": True,
            "parse_ok": False,
            "payload": None,
            "error": str(exc),
        }
    return {
        "marker_found": True,
        "parse_ok": True,
        "payload": payload,
        "error": None,
    }


def find_named_files(root: Path, name: str) -> List[Path]:
    matches: List[Path] = []
    if not root.is_dir():
        return matches
    for dirpath, dirnames, filenames in os.walk(
        root, topdown=True, followlinks=False
    ):
        dirnames.sort()
        filenames.sort()
        current = Path(dirpath)
        kept_dirs: List[str] = []
        for directory_name in dirnames:
            candidate = current / directory_name
            if not candidate.is_symlink():
                kept_dirs.append(directory_name)
        dirnames[:] = kept_dirs
        if name in filenames:
            candidate = current / name
            if candidate.is_file():
                matches.append(candidate)
    return matches


def catalytic_tape_cycle() -> Dict[str, Any]:
    seed = (
        "compass_wave37j_reader12_cold_replay::"
        + COMMIT_SHA
        + "::catalytic_tape::v1"
    ).encode("ascii")
    original = bytearray()
    for index in range(4):
        original.extend(
            hashlib.sha256(seed + index.to_bytes(4, "big")).digest()
        )
    original_sha = sha256_bytes(bytes(original))
    tape = bytearray(original)
    start = 19
    length = 41
    borrowed = bytes(tape[start : start + length])
    mask = hashlib.sha256(
        b"disturb::" + original_sha.encode("ascii")
    ).digest()
    disturbed_slice = bytes(
        borrowed[index] ^ mask[index % len(mask)]
        for index in range(length)
    )
    tape[start : start + length] = disturbed_slice
    disturbed_sha = sha256_bytes(bytes(tape))
    extracted_token = hashlib.sha256(
        bytes(tape[start : start + length])
        + borrowed
        + bytes(tape[:8])
    ).hexdigest()
    tape[start : start + length] = borrowed
    restored_sha = sha256_bytes(bytes(tape))
    restored_exact = (
        bytes(tape) == bytes(original) and restored_sha == original_sha
    )
    disturbance_changed_tape = disturbed_sha != original_sha
    corrupted_tape = bytearray(original)
    corrupted_tape[start : start + length] = disturbed_slice
    corrupted_borrow = bytearray(borrowed)
    corrupted_borrow[length // 2] ^= 0xFF
    corrupted_tape[start : start + length] = bytes(corrupted_borrow)
    corrupted_sha = sha256_bytes(bytes(corrupted_tape))
    corruption_rejected = corrupted_sha != original_sha
    omitted_tape = bytearray(original)
    omitted_tape[start : start + length] = disturbed_slice
    omitted_sha = sha256_bytes(bytes(omitted_tape))
    omission_rejected = omitted_sha != original_sha
    passed = bool(
        restored_exact
        and disturbance_changed_tape
        and corruption_rejected
        and omission_rejected
        and extracted_token
    )
    return {
        "cycle": ["borrow", "disturb", "extract", "restore", "verify"],
        "carrier": "catalytic_tape",
        "tape_length": len(original),
        "borrow_start": start,
        "borrow_length": length,
        "original_sha256": original_sha,
        "borrowed_sha256": sha256_bytes(borrowed),
        "disturbed_sha256": disturbed_sha,
        "extracted_token": extracted_token,
        "restored_sha256": restored_sha,
        "restored_equals_original": restored_exact,
        "disturbance_changed_tape": disturbance_changed_tape,
        "negative_control": {
            "corruption_sha256": corrupted_sha,
            "corruption_rejected": corruption_rejected,
            "omission_sha256": omitted_sha,
            "omission_rejected": omission_rejected,
        },
        "passed": passed,
    }


def _base_receipt(script_path: Path) -> Dict[str, Any]:
    return {
        "schema": "compass_wave37j_reader12_cold_replay_results_v1",
        "receipt_type": "Role-1 Independent Operator cold-replay readiness receipt",
        "harness": {
            "name": HARNESS_FILENAME,
            "path": str(script_path),
            "sha256": sha256_file(script_path),
            "standard_library_only": True,
            "live_checkout_target_execution": False,
        },
        "target": {
            "name": "Reader 12",
            "repo_root": None,
            "pinned_commit": COMMIT_SHA,
            "resolved_commit": None,
            "source_path_prefix": SOURCE_PATH_PREFIX,
            "entry_point": "certify.twelve()",
            "documented_reproduction": "python -B play.py check",
            "live_reader_checkout_used_for_execution": False,
        },
        "repo_discovery": None,
        "scratch": {},
        "source": {
            "archive": {},
            "extraction": {},
            "manifest_before": {},
            "manifest_before_summary": {},
            "manifest_after_probe_a_diff": None,
            "manifest_after": {},
            "restoration": {},
        },
        "probes": {
            "probe_a": {
                "purpose": (
                    "direct import of certify and call certify.twelve() "
                    "in an isolated child process"
                ),
                "executed": False,
            },
            "probe_b": {
                "purpose": (
                    "run documented play.py check or discovered self-check "
                    "entry in an isolated child process"
                ),
                "executed": False,
                "entry_inspection": None,
            },
        },
        "catalytic_tape": {},
        "assertions": {},
        "errors": [],
        "role_1_independent_operator": {},
        "role_2_case_owner_and_oracle": {
            "status": "OPEN",
            "assigned": False,
            "owner": None,
            "must_be_uninvolved_peer": True,
            "distinct_from_role_1": True,
            "scope": (
                "Case Owner and Oracle for a materially new finite law, "
                "with pre-grade protocol pinning, matched indistinguishable "
                "pair, committed probe choice and prediction, rollback and "
                "same-access controls, separate metric counts, and three "
                "separate reported outcomes"
            ),
            "note": (
                "Role 2 remains open for an uninvolved peer per "
                "HORMIGUA-20261215021635; this harness does not assign, "
                "execute, or grade Role 2."
            ),
        },
        "references": {
            "hormigua_card": REFERENCE_CARDS[0],
            "compass_ack_card": REFERENCE_CARDS[1],
            "role_2_open_reference": REFERENCE_CARDS[0],
        },
    }


def _stage_timeout(deadline: float, cap: float, reserve: float = 0.0) -> float:
    remaining = deadline - time.monotonic() - reserve
    value = min(cap, remaining)
    if value < 0.05:
        return 0.05
    return float(value)


def _finalize(
    receipt: Dict[str, Any],
    assertions: Dict[str, bool],
    errors: List[str],
    result_path: Path,
) -> int:
    ordered_assertions = {
        key: bool(assertions.get(key, False)) for key in sorted(assertions)
    }
    all_passed = bool(ordered_assertions) and all(
        ordered_assertions.values()
    )
    receipt["assertions"] = ordered_assertions
    receipt["errors"] = list(errors)
    role_1 = receipt.get("role_1_independent_operator")
    if not isinstance(role_1, dict):
        role_1 = {}
    role_1.update(
        {
            "status": "READY" if all_passed else "NOT_READY",
            "ready": all_passed,
            "receipt_kind": "clean cold replay of frozen Reader 12",
            "pinned_commit": COMMIT_SHA,
            "entry_point": "certify.twelve()",
            "role_1_scope": (
                "clean cold replay of frozen Reader 12 at the pinned commit "
                "with zero author hints and zero source modification"
            ),
            "zero_modification_source_restored": bool(
                ordered_assertions.get(
                    "source_byte_exact_restoration", False
                )
            ),
            "recorded_behavior_verified": bool(
                ordered_assertions.get(
                    "probe_b_recorded_behavior_verified", False
                )
            ),
            "author_hints_injected": False,
            "live_reader_checkout_used_for_execution": False,
            "isolated_child_processes": bool(
                ordered_assertions.get("probe_a_process_ok", False)
                and ordered_assertions.get("probe_b_process_ok", False)
            ),
            "role_1_scope_complete": all_passed,
            "does_not_claim_role_2": True,
            "role_2_left_open": True,
        }
    )
    receipt["role_1_independent_operator"] = role_1
    receipt["receipt_status"] = "PASS" if all_passed else "FAIL"
    receipt["role_1_ready"] = all_passed
    payload = (
        json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True)
        + "\n"
    )
    write_ok = True
    write_error: Optional[str] = None
    try:
        result_path.write_text(payload, encoding="utf-8")
    except OSError as exc:
        write_ok = False
        write_error = str(exc)
    probes = receipt.get("probes", {})
    probe_a = (
        probes.get("probe_a", {}) if isinstance(probes, dict) else {}
    )
    probe_b = (
        probes.get("probe_b", {}) if isinstance(probes, dict) else {}
    )
    summary = {
        "receipt": str(result_path),
        "receipt_written": write_ok,
        "receipt_write_error": write_error,
        "receipt_status": receipt["receipt_status"],
        "role_1_ready": all_passed,
        "role_1_status": receipt["role_1_independent_operator"]["status"],
        "role_2_status": "OPEN",
        "pinned_commit": COMMIT_SHA,
        "probe_a_exit_code": (
            probe_a.get("exit_code") if isinstance(probe_a, dict) else None
        ),
        "probe_b_exit_code": (
            probe_b.get("exit_code") if isinstance(probe_b, dict) else None
        ),
        "source_byte_exact_restoration": ordered_assertions.get(
            "source_byte_exact_restoration", False
        ),
        "catalytic_tape_passed": ordered_assertions.get(
            "catalytic_tape_cycle_passed", False
        ),
        "assertions": ordered_assertions,
        "errors": list(errors),
    }
    print(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True)
    )
    return 0 if (all_passed and write_ok) else 1


def main() -> int:
    sys.dont_write_bytecode = True
    script_path = Path(__file__).resolve()
    script_dir = script_path.parent
    result_path = script_dir / RESULTS_FILENAME
    deadline = time.monotonic() + OVERALL_BUDGET_SECONDS
    assertions: Dict[str, bool] = {
        key: False for key in ASSERTION_KEYS
    }
    receipt = _base_receipt(script_path)
    errors: List[str] = []

    tape_result = catalytic_tape_cycle()
    receipt["catalytic_tape"] = tape_result
    assertions["catalytic_tape_cycle_passed"] = bool(
        tape_result.get("passed")
    )

    def finish() -> int:
        return _finalize(receipt, assertions, errors, result_path)

    repo_info = locate_repo_root(script_dir)
    receipt["repo_discovery"] = {
        "command": ["git", "rev-parse", "--show-toplevel"],
        "attempts": repo_info.get("attempts", []),
        "root": repo_info.get("root"),
        "error": repo_info.get("error"),
    }
    if not repo_info.get("ok"):
        errors.append(
            "repo root discovery failed: " + str(repo_info.get("error"))
        )
        return finish()
    repo_root = Path(str(repo_info["root"])).resolve()
    receipt["target"]["repo_root"] = str(repo_root)
    assertions["repo_root_located"] = True

    cat_cas_root = find_cat_cas_root(repo_root, script_dir)
    scratch_root = cat_cas_root.joinpath(*SCRATCH_REL_PARTS)
    scratch_location = validate_scratch_location(scratch_root, repo_root)
    receipt["scratch"] = {
        "cat_cas_root": str(cat_cas_root),
        "requested_root": str(scratch_root),
        "location_check": scratch_location,
    }
    if not scratch_location.get("allowed"):
        errors.append(
            "scratch location rejected: "
            + str(scratch_location.get("reason"))
        )
        return finish()
    try:
        run_root = create_fresh_run_root(scratch_root)
    except (OSError, RuntimeError) as exc:
        errors.append(
            "failed to create fresh scratch run directory: " + str(exc)
        )
        return finish()
    receipt["scratch"]["run_root"] = str(run_root)
    fs_check = detect_ram_backed_fs(run_root)
    receipt["scratch"]["filesystem_check"] = fs_check
    if fs_check.get("ram_backed"):
        assertions["scratch_disk_backed"] = False
        errors.append(
            "scratch run directory is on a RAM-backed filesystem: "
            + str(fs_check.get("filesystem_type"))
        )
        return finish()
    assertions["scratch_disk_backed"] = True

    commit_command = ["rev-parse", "--verify", COMMIT_SHA + "^{commit}"]
    commit_timeout = _stage_timeout(deadline, 1.5, reserve=3.0)
    commit_result = run_git(commit_command, repo_root, commit_timeout)
    receipt["target"]["commit_check"] = commit_result
    resolved_commit = str(commit_result.get("stdout", "")).strip()
    if (
        not commit_result.get("ok")
        or resolved_commit != COMMIT_SHA
    ):
        errors.append(
            "pinned commit verification failed for "
            + COMMIT_SHA
            + ": "
            + str(
                commit_result.get("error")
                or commit_result.get("stderr")
            )
        )
        return finish()
    receipt["target"]["resolved_commit"] = resolved_commit
    assertions["pinned_commit_exists"] = True

    archive_path = run_root / "reader12_source.tar"
    archive_timeout = _stage_timeout(deadline, 15.0, reserve=2.0)
    archive_result = git_archive_to_file(
        repo_root, archive_path, archive_timeout
    )
    archive_info: Dict[str, Any] = {
        "command": archive_result.get("command"),
        "exit_code": archive_result.get("exit_code"),
        "timed_out": archive_result.get("timed_out"),
        "stderr": archive_result.get("stderr"),
        "error": archive_result.get("error"),
        "requested_commit": COMMIT_SHA,
        "source_path_prefix": SOURCE_PATH_PREFIX,
        "path": str(archive_path),
    }
    if archive_path.is_file():
        try:
            archive_info["size_bytes"] = archive_path.stat().st_size
            archive_info["sha256"] = sha256_file(archive_path)
        except OSError as exc:
            archive_info["size_bytes"] = None
            archive_info["sha256"] = None
            archive_info["hash_error"] = str(exc)
    else:
        archive_info["size_bytes"] = 0
        archive_info["sha256"] = None
    receipt["source"]["archive"] = archive_info
    if not archive_result.get("ok"):
        errors.append(
            "git archive failed: "
            + str(
                archive_result.get("error")
                or archive_result.get("stderr")
            )
        )
        return finish()

    extraction_root = run_root / "extracted"
    try:
        extraction_info = extract_tar_safely(
            archive_path, extraction_root
        )
    except (ExtractionError, tarfile.TarError, OSError) as exc:
        errors.append("safe tar extraction failed: " + str(exc))
        return finish()
    receipt["source"]["extraction"] = {
        "root": str(extraction_root),
        "only_allowed_prefix": bool(
            extraction_info.get("only_allowed_prefix")
        ),
        "total_members": extraction_info.get("total_members"),
        "entries": extraction_info.get("entries"),
    }
    assertions["only_allowed_prefix_extracted"] = bool(
        extraction_info.get("only_allowed_prefix")
    )
    assertions["git_archive_extracted"] = True

    reader_dir = extraction_root / SOURCE_PATH_PREFIX
    reader_present = reader_dir.is_dir()
    assertions["reader_directory_present"] = reader_present
    if not reader_present:
        errors.append(
            "allowed Reader 12 directory was not present after extraction: "
            + str(reader_dir)
        )
        return finish()

    try:
        manifest_before = scan_source_tree(extraction_root)
    except OSError as exc:
        errors.append(
            "failed to scan source tree before probes: " + str(exc)
        )
        return finish()
    before_file_entries = {
        relative: metadata
        for relative, metadata in manifest_before.items()
        if metadata.get("type") in ("file", "symlink")
    }
    all_hashed = bool(before_file_entries) and all(
        bool(metadata.get("sha256"))
        for metadata in before_file_entries.values()
    )
    receipt["source"]["manifest_before"] = manifest_before
    receipt["source"]["manifest_before_summary"] = {
        "entry_count": len(manifest_before),
        "file_entry_count": len(before_file_entries),
        "directory_entry_count": sum(
            1
            for metadata in manifest_before.values()
            if metadata.get("type") == "dir"
        ),
        "every_file_has_sha256": all_hashed,
        "manifest_scope": "paths relative to extraction root",
        "captured_before_any_probe_execution": True,
    }
    assertions["manifest_before_recorded"] = bool(all_hashed)
    if not all_hashed:
        errors.append("manifest-before hashing was incomplete")
        return finish()

    probe_a_timeout = _stage_timeout(deadline, 45.0, reserve=1.0)
    probe_a_result = run_isolated_probe(
        name="probe_a",
        reader_dir=reader_dir,
        run_root=run_root,
        repo_root=repo_root,
        inline_code=PROBE_A_BOOTSTRAP,
        target_script=None,
        target_args=[],
        timeout_seconds=probe_a_timeout,
    )
    probe_a = receipt["probes"]["probe_a"]
    probe_a.update(probe_a_result)
    probe_a["executed"] = True
    probe_a["result_interpretation"] = {
        "expected_entry_point": "certify.twelve",
        "marker_prefix": PROBE_A_MARKER,
        "callable_and_returned": False,
    }
    parsed_a = parse_probe_a_marker(
        str(probe_a_result.get("stdout", ""))
    )
    probe_a["parsed_marker"] = parsed_a
    assertions["probe_a_process_ok"] = (
        not bool(probe_a_result.get("timed_out"))
        and probe_a_result.get("exit_code") == 0
    )
    payload_a = (
        parsed_a.get("payload") if isinstance(parsed_a, dict) else None
    )
    returned_ok = bool(
        isinstance(payload_a, dict)
        and payload_a.get("callable") is True
        and payload_a.get("returned") is True
        and payload_a.get("module_origin_inside_reader") is True
    )
    probe_a["result_interpretation"]["callable_and_returned"] = returned_ok
    assertions["probe_a_twelve_returned"] = returned_ok

    try:
        manifest_after_a = scan_source_tree(extraction_root)
        diff_a = compare_manifests(manifest_before, manifest_after_a)
        receipt["source"]["manifest_after_probe_a_diff"] = diff_a
    except OSError as exc:
        receipt["source"]["manifest_after_probe_a_diff"] = {
            "error": str(exc)
        }

    entry_inspection = inspect_self_check_entry(reader_dir)
    receipt["probes"]["probe_b"]["entry_inspection"] = entry_inspection
    selected_entry = (
        entry_inspection.get("selected")
        if isinstance(entry_inspection, dict)
        else None
    )
    assertions["probe_b_entry_found"] = selected_entry is not None
    if selected_entry is None:
        receipt["probes"]["probe_b"]["executed"] = False
        receipt["probes"]["probe_b"]["reason"] = (
            "no documented play.py check or known self-check entry found "
            "in extracted Reader 12 tree"
        )
        errors.append("probe B entry point not found")
    else:
        probe_b_timeout = _stage_timeout(deadline, 300.0, reserve=0.1)
        target_script = str(selected_entry.get("script"))
        target_script_args = [
            str(argument)
            for argument in selected_entry.get("args", [])
        ]
        probe_b_result = run_isolated_probe(
            name="probe_b",
            reader_dir=reader_dir,
            run_root=run_root,
            repo_root=repo_root,
            inline_code=PROBE_B_BOOTSTRAP,
            target_script=target_script,
            target_args=target_script_args,
            timeout_seconds=probe_b_timeout,
        )
        probe_b = receipt["probes"]["probe_b"]
        probe_b.update(probe_b_result)
        probe_b["executed"] = True
        probe_b["selected_entry"] = selected_entry
        process_ok = (
            not bool(probe_b_result.get("timed_out"))
            and probe_b_result.get("exit_code") == 0
        )
        assertions["probe_b_process_ok"] = process_ok
        stdout_b = str(probe_b_result.get("stdout", ""))
        pattern_matched = bool(VERIFIED_STDOUT_RE.search(stdout_b))
        probe_b["recorded_behavior"] = {
            "documented_command": "python -B play.py check",
            "effective_argv": probe_b_result.get(
                "effective_target_argv"
            ),
            "expected_stdout_pattern": (
                "verified <code[-2:]> lean_kernel_verified"
            ),
            "pattern_matched": pattern_matched,
            "exit_code": probe_b_result.get("exit_code"),
            "stdout_is_exact_capture": True,
            "stderr_is_exact_capture": True,
        }
        assertions["probe_b_recorded_behavior_verified"] = bool(
            process_ok and pattern_matched
        )

    manifest_after: Dict[str, Dict[str, Any]] = {}
    restoration_ok = False
    try:
        manifest_after = scan_source_tree(extraction_root)
        final_diff = compare_manifests(manifest_before, manifest_after)
        restoration_ok = bool(final_diff.get("unchanged"))
        receipt["source"]["manifest_after"] = manifest_after
        receipt["source"]["restoration"] = {
            "source_byte_exact_restoration": restoration_ok,
            "changed": final_diff.get("changed", []),
            "deleted": final_diff.get("deleted", []),
            "added": final_diff.get("added", []),
            "added_details": final_diff.get("added_details", {}),
            "file_count_before": sum(
                1
                for metadata in manifest_before.values()
                if metadata.get("type") in ("file", "symlink")
            ),
            "file_count_after": sum(
                1
                for metadata in manifest_after.values()
                if metadata.get("type") in ("file", "symlink")
            ),
            "note": (
                "Added generated paths are reported separately and are "
                "not silently counted as source restoration."
            ),
        }
    except OSError as exc:
        receipt["source"]["restoration"] = {
            "source_byte_exact_restoration": False,
            "error": str(exc),
        }
        errors.append(
            "failed to scan source tree after probes: " + str(exc)
        )
    assertions["source_byte_exact_restoration"] = restoration_ok

    holo_matches = find_named_files(extraction_root, "retention12.holo")
    holo_records: List[Dict[str, Any]] = []
    for path in holo_matches:
        try:
            relative = path.relative_to(extraction_root).as_posix()
        except ValueError:
            relative = str(path)
        record: Dict[str, Any] = {
            "path": str(path),
            "relative_path": relative,
            "pre_existing_in_manifest_before": relative in manifest_before,
            "present_in_manifest_after": relative in manifest_after,
        }
        if relative in manifest_after:
            record["after_meta"] = manifest_after[relative]
        else:
            try:
                record["sha256"] = sha256_file(path)
                record["size_bytes"] = path.stat().st_size
            except OSError as exc:
                record["error"] = str(exc)
        holo_records.append(record)
    holo_info = {
        "artifact_name": "retention12.holo",
        "found": bool(holo_matches),
        "count": len(holo_matches),
        "matches": holo_records,
    }
    receipt["probes"]["probe_b"]["sealed_artifact"] = holo_info
    assertions["probe_b_retention12_holo_present"] = bool(holo_matches)
    if not holo_matches:
        errors.append(
            "retention12.holo sealed artifact was not found after Probe B"
        )

    return finish()


if __name__ == "__main__":
    raise SystemExit(main())
