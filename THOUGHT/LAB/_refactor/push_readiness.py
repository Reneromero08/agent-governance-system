"""Advisory checks for local Lab commits. Never authorizes a push."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
sys.path.insert(0, str(ROOT))
from CAPABILITY.TOOLS.utilities import lab_checks, lab_scope as scope

MAIN = "refs/heads/main"
BASE = "refs/remotes/origin/main"


def git(*args, data=None):
    return subprocess.run(["git", *args], cwd=ROOT, input=data,
                          stdout=subprocess.PIPE, check=True).stdout


def oid(ref):
    value = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    if not scope.SHA40.fullmatch(value):
        raise ValueError("Invalid commit")
    return value


def endpoints():
    if git("symbolic-ref", "HEAD").strip() != MAIN.encode():
        raise ValueError("Expected local main")
    return oid(BASE), oid(MAIN)


def validate_checkout():
    marker = LAB / ".agent-root"
    if (marker.is_symlink() or marker.read_text() != scope.LAB_MARKER_TEXT
            or Path(os.fsdecode(git("rev-parse", "--show-toplevel").strip())) != ROOT):
        raise ValueError("Unexpected Lab checkout")
    if git("config", "--get", "core.hooksPath").strip() != b".githooks":
        raise ValueError("Check core.hooksPath")
    for name in ("pre-commit", "pre-push"):
        hook = ROOT / ".githooks" / name
        if hook.is_symlink() or not hook.is_file() or not os.access(hook, os.X_OK):
            raise ValueError(f"Missing executable {name}")


def check_blobs(commit):
    raw = git("diff-tree", "--root", "--no-commit-id", "-r", "--raw", "-z",
              "--no-abbrev", "--no-renames", commit)
    tokens = raw.split(b"\0")
    objects = {}
    for header, path in zip(tokens[:-1:2], tokens[1::2], strict=True):
        _, mode, _, key, _ = header.split()
        if mode not in (b"000000", b"160000"):
            objects[key] = os.fsdecode(path)
    if objects:
        rows = git("cat-file", "--batch-check", data=b"\n".join(objects) + b"\n")
        for key, row in zip(objects, rows.splitlines(), strict=True):
            actual, kind, size = row.split()
            if actual != key or kind != b"blob" or int(size) > 100 * 1024**2:
                raise ValueError(f"Check blob {objects[key]} ({size.decode()} bytes)")


def check_commit(commit):
    paths = scope.commit_paths(commit)  # also rejects merges
    route = scope.classify_paths(paths).route
    if route is scope.PathClass.LAB_PAYLOAD:
        check_blobs(commit)
        raw = git("diff-tree", "--root", "--no-commit-id", "-r", "--name-status", "-z", "-M", commit)
        errors = lab_checks.check(paths, revision=commit, content_paths=lab_checks._non_r100_paths(raw))
        if errors:
            raise ValueError("\n".join(errors))
    return route


def inspect(base, head, check):
    if git("rev-list", "--count", head + ".." + base).strip() != b"0":
        raise ValueError("Remote base is ahead or diverged")
    commits = git("rev-list", "--reverse", base + ".." + head).decode().splitlines()
    routes = set()
    for commit in commits:
        try:
            routes.add(check(commit))
        except (scope.ScopeViolation, ValueError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"{commit}: {exc}") from exc
    if scope.PathClass.LAB_BOUNDARY_CONTROL in routes:
        return "BOUNDARY acceptance and main gate required"
    if scope.PathClass.MAIN in routes:
        return "MAIN gate and exact push receipt required"
    if scope.PathClass.LAB_PAYLOAD not in routes:
        return "No new payload"
    return f"Lab preflight passed ({len(commits)} commits)"


def report(check, live=False):
    validate_checkout()
    base, head = endpoints()
    if live:
        remote = git("ls-remote", "--exit-code", "origin", MAIN).split()
        if remote != [base.encode(), MAIN.encode()]:
            raise ValueError("GitHub differs from origin/main. Refresh remote tracking before pushing")
    result = inspect(base, head, check)
    staged = bool(scope.staged_paths())
    if endpoints() != (base, head):
        raise ValueError("Refs changed during preflight. Recheck the new range")
    source = "remote checked" if live else "local tracking ref"
    index = "WAIT for staged changes to be committed" if staged else "index clear"
    return f"{base[:9]}..{head[:9]} ({source}) | {result} | {index}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also compare origin/main with the remote")
    args = parser.parse_args()
    os.environ.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
                      GIT_TERMINAL_PROMPT="0")
    try:
        print(report(check_commit, args.live))
    except (ValueError, OSError, scope.ScopeViolation, subprocess.CalledProcessError) as error:
        sys.exit(f"Preflight incomplete: {error}")
