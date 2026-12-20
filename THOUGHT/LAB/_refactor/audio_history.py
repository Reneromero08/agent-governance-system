"""Offline checks for the original D02 branch and its later consolidation."""
import hashlib
import os
from pathlib import Path
import subprocess

BATCH = Path("01_FULL_REPO_BACKUPS/2026-12-20_D02_audio_history")
RECEIPT = Path(__file__).resolve().parents[1] / "_archive/2026-12-20_d02_audio_history.sha256"
START = "3ea54416dd42b6dec3cc4d43af52fc774c91fd1e"
SEAL = "6e9112f78ef5b18dfa4ed8c646b80202a68a2d4b"
FINAL = "ca9c90490c169692690bb29c5713f84bcba08ed4"
SECOND_SEAL = "55e9cf999b663379b8b688270dc7e336f7dbb275"
SECOND_FINAL = "a128af257a112519e9e4a1d6dd1086bc41eb9bdb"


def check_bundle(root):
    folder = root / BATCH
    sums = (folder / "SHA256SUMS").read_bytes()
    if sums != RECEIPT.read_bytes():
        raise ValueError("Audio recovery receipt mismatch")
    members = set()
    for row in sums.decode().splitlines():
        pin, name = row.split("  ", 1)
        path = folder / name
        if (name in members or name not in {"audio.bundle", "ARCHIVE_MANIFEST.md", "inventory.tsv"}
                or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())):
            raise ValueError("Unexpected recovery member")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
                raise ValueError(f"Changed recovery member {name}")
        members.add(name)
    if len(members) != 3:
        raise ValueError("Incomplete audio recovery receipt")


def run_git(objects, *args):
    env = dict(os.environ, GIT_OBJECT_DIRECTORY=str(objects.resolve()),
               GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
    env.pop("GIT_ALTERNATE_OBJECT_DIRECTORIES", None)
    return subprocess.check_output(["git", *args], cwd=RECEIPT.parents[3], env=env)


def verify(objects, package, old, ids):
    """Read explicitly supplied Git objects. No fetch, ref changes or checkout."""
    if ids != (START, SEAL):
        raise ValueError("Unexpected original citations")
    if not objects.is_dir() or (objects / "info/alternates").exists():
        raise ValueError("Supply a standalone recovered object directory")

    def git(*args):
        return run_git(objects, *args)

    def entries(commit):
        result = {}
        for row in git("ls-tree", "-rz", "--full-tree", commit, "--", old).split(b"\0"):
            if not row:
                continue
            info, path = row.decode().split("\t", 1)
            mode, kind, oid = info.split()
            if kind != "blob" or mode not in ("100644", "100755") or not path.startswith(old):
                raise ValueError("Unexpected audio tree entry")
            result[path[len(old):]] = oid
        return result

    for tip, parent in ((FINAL, SEAL), (SECOND_FINAL, SECOND_SEAL)):
        if git("show", "-s", "--format=%P", tip).decode().strip() != parent:
            raise ValueError("Unexpected verification parent")
    git("merge-base", "--is-ancestor", START, SEAL)
    sealed, final = entries(SEAL), entries(FINAL)
    if entries(START) or len(sealed) != 10 or len(final) != 24:
        raise ValueError("Unexpected package scope")
    if ("adjudicator.py" in sealed or "adjudicator.py" not in final
            or not {"PROSPECTIVE_RAW_RESULTS.json", "PROSPECTIVE_RAW_SEAL.json"} <= sealed.keys()
            or {name for name in sealed if sealed[name] != final.get(name)} != {"ARCHITECTURE.md"}):
        raise ValueError("Raw seal or adjudication order changed")
    for original, later in ((SEAL, SECOND_SEAL), (FINAL, SECOND_FINAL)):
        if git("rev-parse", original + ":" + old.rstrip("/")) != git(
                "rev-parse", later + ":" + old.rstrip("/")):
            raise ValueError("Consolidated package differs")
    for commit, files in ((SEAL, sealed), (FINAL, final)):
        paths = git("diff", "--no-renames", "--name-only", "-z", START, commit, "--")
        if set(paths.decode().split("\0")[:-1]) != {old + name for name in files}:
            raise ValueError("Changes outside original package")
    for name, oid in final.items():
        path = package / name
        if path.is_symlink() or path.read_bytes() != git("cat-file", "blob", oid):
            raise ValueError(f"Historical bytes differ for {name}")
    return {"seal": SEAL, "final": FINAL, "sealed_files": len(sealed),
            "final_files": len(final), "consolidated_trees_match": True}
