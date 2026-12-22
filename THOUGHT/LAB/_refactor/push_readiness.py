"""Advisory checks for local Lab commits. Never authorizes a push."""
import argparse
from contextlib import closing
import hashlib
import sqlite3
import os
from pathlib import Path
import subprocess
import sys

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
sys.path.insert(0, str(ROOT))
from CAPABILITY.TOOLS.utilities import lab_checks, lab_scope as scope, pre_push_guard, snapshot_push

if __package__:
    from . import install_push_readiness as install
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import install_push_readiness as install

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


def policy():
    digest = hashlib.sha256()
    for data in (os.fsencode(ROOT), sys.version.encode(), os.fsencode(sys.executable),
                 git("--version"), *(p.read_bytes() for p in install.INPUTS)):
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


class Verified:
    """Cache successes for immutable Lab commits only. No push hook reads this."""

    def __init__(self, db, version):
        self.db = db
        self.version = version
        self.hits = self.checked = 0
        db.execute("CREATE TABLE IF NOT EXISTS verified (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL)")

    def __call__(self, commit):
        if not scope.SHA40.fullmatch(commit):
            raise ValueError("Expected a full commit ID")
        key = hashlib.sha256((self.version + commit).encode()).hexdigest()
        if self.db.execute("SELECT 1 FROM verified WHERE id=? AND fingerprint=?", (commit, key)).fetchone():
            self.hits += 1
            return scope.PathClass.LAB_PAYLOAD
        route = check_commit(commit)
        self.checked += 1
        if route is scope.PathClass.LAB_PAYLOAD:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO verified VALUES(?,?)", (commit, key))
        return route


def cached_report(live):
    state = install.STATE
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = state / "verified.sqlite"
    if state.resolve() != state or path.is_symlink():
        raise ValueError("Linked preflight cache")
    if (git("rev-parse", "--is-shallow-repository").strip() != b"false"
            or (ROOT / ".git/info/grafts").exists() or git("replace", "-l").strip()):
        raise ValueError("Use --fresh for shallow or substituted history")
    with closing(sqlite3.connect(path)) as db:
        version = policy()
        check = Verified(db, version)
        result = report(check, live)
        if version != policy():
            raise ValueError("Preflight policy changed during validation")
        return f"{result} | {check.checked} checked, {check.hits} reused"


def snapshot_status(base, head, main, strict=False):
    ref = pre_push_guard.PushRef(head, head, MAIN, base)
    url = os.fsdecode(git("remote", "get-url", "origin").strip())
    snapshot_push.validate(f"{base}..{head}", (ref,), "origin", url)
    if main:
        token = snapshot_push.receipt_path(f"{base}..{head}")
        if not token.is_file():
            token = ROOT / "LAW/CONTRACTS/_runs/ALLOW_PUSH.token"
        receipt = pre_push_guard.load_receipt(token)
        decision = pre_push_guard.validate_push((ref,), receipt)
        if not decision.allowed:
            if strict:
                raise ValueError(f"MAIN snapshot blocked: {decision.reason}")
            return f"MAIN snapshot blocked: {decision.reason}"
        return "MAIN snapshot has matching receipt"
    return "Lab snapshot eligible for fresh hook checks"


def inspect(base, head, check, snapshots=False, strict=False):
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
        if strict:
            raise ValueError("Boundary maintenance needs the ordinary push route")
        return "BOUNDARY acceptance and main gate required (ordinary push only)"
    if scope.PathClass.MAIN in routes:
        if snapshots:
            return snapshot_status(base, head, True, strict)
        return "MAIN gate and exact push receipt required"
    if scope.PathClass.LAB_PAYLOAD not in routes:
        if strict:
            raise ValueError("No new payload for snapshot")
        return "No new payload"
    result = f"Lab preflight passed ({len(commits)} commits)"
    return result + " | " + snapshot_status(base, head, False) if snapshots else result


def report(check, live=False, pin=None):
    validate_checkout()
    base, head = endpoints()
    if pin is not None:
        expected, _, tip = pin.partition("..")
        if expected != base or not scope.SHA40.fullmatch(tip) or tip == base:
            raise ValueError("Expected current origin/main..TIP as two distinct full commit IDs")
        head = tip
    if live:
        remote = git("ls-remote", "--exit-code", "origin", MAIN).split()
        if remote != [base.encode(), MAIN.encode()]:
            raise ValueError("GitHub differs from origin/main. Refresh remote tracking before pushing")
    result = inspect(base, head, check, True, pin is not None)
    staged = bool(scope.staged_paths())
    current_base, current_head = endpoints()
    if current_base != base or (pin is None and current_head != head):
        raise ValueError("Refs changed during preflight. Recheck the new range")
    source = "remote checked" if live else "local tracking ref"
    index = "staging active: WAIT for ordinary push only" if staged else "index clear"
    return f"{base[:9]}..{head[:9]} ({source}) | {result} | {index}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also compare origin/main with the remote")
    parser.add_argument("--fresh", action="store_true", help="Check every outgoing commit without the cache")
    parser.add_argument("--snapshot", metavar="BASE..TIP", help="Check a pinned range without the cache")
    args = parser.parse_args()
    os.environ.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
                      GIT_TERMINAL_PROMPT="0")
    try:
        if args.snapshot is not None or args.fresh:
            print(report(check_commit, args.live, args.snapshot))
        else:
            print(cached_report(args.live))
    except (ValueError, OSError, sqlite3.Error, scope.ScopeViolation, subprocess.CalledProcessError) as error:
        sys.exit(f"Preflight incomplete: {error}")
