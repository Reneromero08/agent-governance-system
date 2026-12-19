"""Compare Git artifacts and explicitly registered controls. Never interpret card commands.

Reviewed local attachments live only in the ignored checkout-local file
_refactor/.board-local/artifact-attachments.tsv. Its first line is the
lowercase SHA-256 of the remaining bytes (a partial-write guard, not
authentication). Remaining LF-terminated rows contain six TAB fields:
card_id, board_version, Lab-relative-path, source_commit, historical_git_blob,
baseline_git_blob. Versions are 64 lowercase hex; Git IDs are full SHA-1 or
SHA-256 hex; paths use the Lab-relative safe-path rules. Rows are keyed by
card ID, exact body SHA-256 and path; duplicates/malformed data are rejected.
Attachments apply only to exact current bodies with matching header tags and
no inline pins. Inline pins and controls stay authoritative, staged checks
never read local data, and receipts report local-artifacts-match, never
reproduction. To activate reviewed data, place the exact TSV at that fixed
path; no card edits are needed. Missing or corrupt files are normal no-ops.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess

LAB = Path(__file__).resolve().parents[1]
LOCAL_ATTACHMENTS = Path("_refactor/.board-local/artifact-attachments.tsv")
_ATTACHMENT_CACHE = {}
_CARD_ID = re.compile(r"[A-Z][A-Z0-9]*-[0-9]+")
_GIT_ID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_HEADER = re.compile(r"## \d{4}-\d{2}-\d{2} \| ([^\s·]+) ·")


def valid_path(name):
    path = Path(name)
    return (name.isprintable() and path.parts and not path.is_absolute() and path.as_posix() == name
            and not any(part.startswith(".") for part in path.parts))


def _inline_artifacts(body):
    result = {}
    for line in body.splitlines():
        if not line.startswith(("**Artifact**", "**Artifact:**")):
            continue
        match = re.fullmatch(r"\*\*Artifact\*\* ([a-f0-9]{40}(?:[a-f0-9]{24})?) (.+)", line)
        if not match or not valid_path(match[2]) or match[2] in result:
            raise ValueError("Expected distinct **Artifact** Git-blob Lab-relative-path lines")
        result[match[2]] = match[1]
    return result


def _parse_attachments(raw):
    first, separator, rest = raw.partition(b"\n")
    if (not separator or not re.fullmatch(rb"[0-9a-f]{64}", first)
            or hashlib.sha256(rest).hexdigest().encode() != first
            or not rest.endswith(b"\n")):
        return {}
    result, seen = {}, set()
    for raw_line in rest[:-1].split(b"\n"):
        try:
            fields = raw_line.decode("utf-8").split("\t")
        except UnicodeDecodeError:
            return {}
        if len(fields) != 6:
            return {}
        card_id, version, path, commit, historical, baseline = fields
        if (not _CARD_ID.fullmatch(card_id) or not _SHA256.fullmatch(version)
                or not valid_path(path) or not all(_GIT_ID.fullmatch(value) for value in (commit, historical, baseline))):
            return {}
        key = (card_id, version, path)
        if key in seen:
            return {}
        seen.add(key)
        result.setdefault((card_id, version), {})[path] = (commit, historical, baseline)
    return result


PORTABLE = Path("_refactor/board_pins_20261219.tsv")
REVIEWED = b"a8ce3e0970fe886dbcdece9ea697731ae9606fc02b478cb50aaaeb4f86f08cb9"


def _local_rows():
    return _read_rows(LOCAL_ATTACHMENTS)


def _portable_rows(staged=False):
    if not staged:
        return _read_rows(PORTABLE)
    result = subprocess.run(["git", "show", f":./{PORTABLE}"], cwd=LAB,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return _reviewed_rows(result.stdout) if not result.returncode else {}


def _reviewed_rows(raw):
    return _parse_attachments(raw) if raw.startswith(REVIEWED + b"\n") else {}


def _read_rows(relative):
    path = LAB / relative
    current = LAB
    for part in relative.parts:
        current = current / part
        try:
            info = current.lstat()
        except OSError:
            return {}
        if stat.S_ISLNK(info.st_mode):
            return {}
    if not stat.S_ISREG(info.st_mode):
        return {}
    signature = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, info.st_ctime_ns)
    key = str(path)
    cached = _ATTACHMENT_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    fd = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(path, flags)
        opened = os.fstat(fd)
        opened_signature = (opened.st_dev, opened.st_ino, opened.st_mtime_ns,
                            opened.st_size, opened.st_ctime_ns)
        if not stat.S_ISREG(opened.st_mode) or opened_signature != signature:
            return {}
        source = os.fdopen(fd, "rb")
        fd = -1
        with source:
            raw = source.read()
    except OSError:
        return {}
    finally:
        if fd >= 0:
            os.close(fd)
    data = _reviewed_rows(raw) if relative == PORTABLE else _parse_attachments(raw)
    _ATTACHMENT_CACHE[key] = (signature, data)
    return data


def _local_match(body, tag=None, snapshot=None):
    heading = _HEADER.match(body)
    card_id = heading[1] if heading else None
    if not card_id or card_id in CONTROLS or (tag is not None and tag != card_id):
        return {}, card_id
    if snapshot is None:
        snapshot = _local_rows()
    version = hashlib.sha256(body.encode()).hexdigest()
    return snapshot.get((card_id, version), {}), card_id


def artifacts(body, staged=False, tag=None, snapshot=None, portable=None):
    inline = _inline_artifacts(body)
    if inline:
        return inline
    if portable is None:
        portable = _portable_rows(staged)
    rows, _ = _local_match(body, tag, portable)
    if not rows and not staged:
        rows, _ = _local_match(body, tag, snapshot)
    return {path: values[2] for path, values in rows.items()}


def inventory(names, staged=False):
    if not names:
        return {}
    if any(not valid_path(name) for name in names):
        raise ValueError("Use tracked Lab-relative evidence paths")
    def git(*args):
        return subprocess.check_output(["git", "--literal-pathspecs", *args, "-z", "--", *sorted(names)],
                                       cwd=LAB).decode().split("\0")
    # diff-files defaults to repository paths. ls-files returns paths relative
    # to this Lab, so both must use the same base before checking for edits.
    dirty = set() if staged else set(git("diff-files", "--relative", "--name-only", "--no-ext-diff"))
    current = {}
    for row in git("ls-files", "--stage"):
        if row:
            info, name = row.split("\t", 1)
            mode, blob, stage = info.split()
            if mode in {"100644", "100755"} and stage == "0" and name in names and name not in dirty:
                current[name] = blob
    return current


def drift(posts, staged=False):
    pins = {}
    snapshot = {} if staged else _local_rows()
    portable = _portable_rows(staged)
    for tag, msg in posts.items():
        files = artifacts(msg.body, staged=staged, tag=tag, snapshot=snapshot, portable=portable)
        if files:
            pins[tag] = files
    current = inventory({path for files in pins.values() for path in files}, staged)
    return {tag: paths for tag, files in pins.items()
            if (paths := [name for name, blob in files.items() if current.get(name) != blob])}


def artifact_lines(names):
    current = inventory(set(names))
    if missing := set(names) - current.keys():
        raise ValueError(f"Untracked, dirty or nonregular artifacts: {sorted(missing)}")
    for name in dict.fromkeys(names):
        print(f"**Artifact** {current[name]} {name}")


def rotation():
    """Independent NumPy calculation. No imports from the cited experiment."""
    import numpy as np
    rng = np.random.default_rng(427)
    anchors = rng.normal(size=(64, 16))
    held = rng.normal(size=(218, 16))
    rotation = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    target = held @ rotation
    def nearest(a, b, k):
        distance = ((a[:, None] - b[None, :]) ** 2).sum(axis=-1)
        return np.argsort(distance, axis=1)[:, :k]
    def neighbors(a):
        return [set(row) for row in nearest(a, a, 11)[:, 1:]]
    baseline = neighbors(target)
    results = []
    for pairs in (None, anchors, anchors[rng.permutation(len(anchors))]):
        aligned = held
        if pairs is not None:
            u, _, vt = np.linalg.svd(anchors.T @ (pairs @ rotation))
            aligned = held @ (u @ vt)
        hits = int((nearest(aligned, target, 1).ravel() == np.arange(len(target))).sum())
        results.append([hits, neighbors(aligned) == baseline])
    return results


def dimension():
    import numpy as np
    raw = np.random.default_rng(427).normal(size=(128, 16))
    rows = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    rows -= rows.mean(0)
    singular = np.linalg.svd(rows, compute_uv=False)
    covariance = rows.T @ rows
    return [round(float(x), 8) for x in (
        (singular ** 2).sum() ** 2 / (singular ** 4).sum(),
        covariance.trace() ** 2 / np.square(covariance).sum())]


# Bind the reviewed question, author, conditions and evidence to the precise
# card version. Cards never supply a module name, expression or executable.
CONTROLS = {
    "BOARD-20261214050510": ("dfd361eb1592b1d6724303896d4432dc3b42538e119d58a6b6e5a276c47ca268", rotation, [[1, True], [218, True], [2, True]]),
    "BOARD-20261214050511": ("aae7710e3da26068137e8dc68570fd83345f76ced51ae52d9fddbf26542c6a8d", dimension, [14.40968775, 14.40968775]),
}


def receipt(msg, changes):
    if msg.tag in changes:
        raise ValueError(f"Review {msg.tag} before reuse: {changes[msg.tag]}")
    inline = _inline_artifacts(msg.body)
    if msg.tag in CONTROLS:
        expected_version, check, expected = CONTROLS[msg.tag]
        if msg.version != expected_version:
            raise ValueError("Reviewed card changed. Revalidate the control before running it")
        data = dict(card=msg.tag, version=msg.version, artifacts=inline)
        actual = check()
        if actual != expected:
            raise ValueError(f"Control mismatch: {actual!r}")
        data.update(check=check.__name__, result=actual, status="reproduced")
    elif inline:
        data = dict(card=msg.tag, version=msg.version, artifacts=inline, status="artifacts-match")
    else:
        rows, card_id = _local_match(msg.body, msg.tag, _portable_rows())
        source = "portable" if rows else "local"
        if not rows:
            rows, card_id = _local_match(msg.body, msg.tag)
        body_version = hashlib.sha256(msg.body.encode()).hexdigest()
        if not rows or card_id != msg.tag or msg.version != body_version:
            raise ValueError("No registered control or artifact hashes. Manual review required")
        files = {path: values[2] for path, values in rows.items()}
        # Do not trust an earlier corrections() map for local attachments.
        current = inventory(set(files))
        if any(current.get(path) != blob for path, blob in files.items()):
            raise ValueError(f"{source.title()} attached artifacts changed, dirty or missing. Review before reuse")
        attachments = {
            path: {"source_commit": values[0], "historical_git_blob": values[1]}
            for path, values in rows.items()
        }
        data = dict(card=msg.tag, version=msg.version, artifacts=files,
                    attachments=attachments, status=f"{source}-artifacts-match")
    data["receipt_sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data
