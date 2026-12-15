"""Compare Git artifacts and explicitly registered controls. Never interpret card commands."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

LAB = Path(__file__).resolve().parents[1]


def valid_path(name):
    path = Path(name)
    return (name.isprintable() and path.parts and not path.is_absolute() and path.as_posix() == name
            and not any(part.startswith(".") for part in path.parts))


def artifacts(body):
    result = {}
    for line in body.splitlines():
        if not line.startswith(("**Artifact**", "**Artifact:**")):
            continue
        match = re.fullmatch(r"\*\*Artifact\*\* ([a-f0-9]{40}(?:[a-f0-9]{24})?) (.+)", line)
        if not match or not valid_path(match[2]) or match[2] in result:
            raise ValueError("Expected distinct **Artifact** Git-blob Lab-relative-path lines")
        result[match[2]] = match[1]
    return result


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
    pins = {tag: artifacts(msg.body) for tag, msg in posts.items() if "**Artifact" in msg.body}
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
    files = artifacts(msg.body)
    data = dict(card=msg.tag, version=msg.version, artifacts=files)
    if msg.tag in CONTROLS:
        expected_version, check, expected = CONTROLS[msg.tag]
        if msg.version != expected_version:
            raise ValueError("Reviewed card changed. Revalidate the control before running it")
        actual = check()
        if actual != expected:
            raise ValueError(f"Control mismatch: {actual!r}")
        data.update(check=check.__name__, result=actual, status="reproduced")
    elif files:
        data.update(status="artifacts-match")
    else:
        raise ValueError("No registered control or artifact hashes. Manual review required")
    data["receipt_sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data
