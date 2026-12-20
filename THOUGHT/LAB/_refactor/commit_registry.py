"""Read-only JSON commit references. An object match does not verify a claim."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import subprocess

LAB = Path(__file__).resolve().parents[1]
INDEX = Path(__file__).with_name("commit_registry.tsv")
RECEIPT = LAB / "_archive/2026-12-20_d02_audio_history.sha256"
FIELD = r'"[a-zA-Z0-9_]*(git_head|commit|commit_sha)"[[:space:]]*:[[:space:]]*"[0-9a-fA-F]{40}"'


def available(ids, objects=None):
    if not ids:
        return set()
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    if objects:
        if not objects.is_dir() or (objects / "info/alternates").exists():
            raise ValueError("Expected isolated Git objects")
        env["GIT_OBJECT_DIRECTORY"] = str(objects.resolve())
        env.pop("GIT_ALTERNATE_OBJECT_DIRECTORIES", None)
    rows = subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "--batch-check"], cwd=LAB, env=env,
        input="".join(key + "\n" for key in sorted(ids)), text=True)
    return {line.split()[0] for line in rows.splitlines() if line.split()[1] == "commit"}


def inventory(revision):
    rows = subprocess.check_output([
        "git", "grep", "-InoE", FIELD, revision, "--", "CAT_CAS/*.json",
        ":(exclude,icase)*board*", ":(exclude)*quantum_simulator*", ":(exclude)*shor*"],
        cwd=LAB, text=True)
    sources = {}
    for row in rows.splitlines():
        _, name, line, field = row.split(":", 3)
        key = field[-41:-1].lower()
        if key != "0" * 40:
            sources.setdefault(name, {})[key] = int(line)
    for name, refs in sorted(sources.items()):
        raw = subprocess.check_output(["git", "cat-file", "blob", revision + ":./" + name], cwd=LAB)
        yield name, hashlib.sha256(raw).hexdigest(), refs


def build(revision, objects):
    sources = list(inventory(revision))
    ids = {key for _, _, refs in sources for key in refs}
    local = available(ids)
    from . import audio_history
    recovered = available(ids - local, objects)
    reachable = audio_history.run_git(objects, "rev-list", audio_history.FINAL, audio_history.SECOND_FINAL)
    recovered.intersection_update(reachable.decode().splitlines())
    for name, sha, refs in sources:
        labels = []
        for key, line in sorted(refs.items()):
            basis = "local" if key in local else "d02" if key in recovered else "unresolved"
            labels.append(f"{key}:{line}:{basis}")
        yield "\t".join([name, sha, *labels])


def entries():
    for row in INDEX.read_text().splitlines():
        name, sha, *refs = row.split("\t")
        if not name.startswith("CAT_CAS/") or ".." in Path(name).parts or not name.endswith(".json"):
            raise ValueError(name)
        for ref in refs:
            key, line, basis = ref.split(":")
            if not re.fullmatch("[a-f0-9]{40}", key) or basis not in ("local", "d02", "unresolved"):
                raise ValueError(ref)
            yield "THOUGHT/LAB/" + name, sha, key, int(line), basis


def edges(db):
    tracked = dict(db.execute("SELECT path,sha FROM files WHERE tracked=1"))
    rows = list(entries())
    local = available({key for _, _, key, _, basis in rows if basis == "local"})
    receipt = hashlib.sha256(RECEIPT.read_bytes()).hexdigest()
    if receipt != "0cb2d196dd616343433e3efa246baf708ed163315f0d6d3d9e4334b4f29bf651":
        raise ValueError("Recheck the D02 bundle against the new receipt")
    for src, sha, key, line, basis in rows:
        if tracked.get(src) != sha or basis == "unresolved":
            continue
        if basis == "local" and key not in local:
            continue
        if basis == "d02" and tracked.get(str(RECEIPT.relative_to(LAB.parents[1]))) != receipt:
            continue
        yield src, "git/" + key, "commit", basis, line, ""


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-from", type=Path, help="Verified D02 objects, emit TSV to stdout")
    opts = parser.parse_args()
    if opts.build_from:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
        for row in build(head, opts.build_from):
            print(row)
    else:
        print(dict(Counter(dict((key, basis) for _, _, key, _, basis in entries()).values())))
