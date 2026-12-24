"""Prepare locked source inputs and Mathlib in an empty disk-backed build directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tarfile

from rebuild import HERE, LEAN


def extract(spec, work, dest, hashes):
    name, rev = spec["name"], spec["rev"]
    repo = spec["url"].removeprefix("https://github.com/").removesuffix(".git")
    if repo.count("/") != 1 or len(rev) != 40:
        raise ValueError(spec)
    archive = work / (name + ".tgz")
    if not archive.exists():
        sp.run(["curl", "-fsSL", "--retry", "3", "--max-time", "300",
                f"https://codeload.github.com/{repo}/tar.gz/{rev}", "-o", archive], check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError("archive mismatch: " + name)
    dest.mkdir(parents=True)
    with tarfile.open(archive) as src:
        for member in src:
            prefix, _, suffix = member.name.partition("/")
            if not prefix.endswith("-" + rev):
                raise ValueError(member.name)
            if not suffix or (name == "abc" and not suffix.startswith("src/")):
                continue
            member.name = suffix
            src.extract(member, dest, filter="data")
    return dict(spec, type="path", dir=str(dest))


def main(work):
    if LEAN not in sp.check_output(["lean", "--version"], text=True):
        raise ValueError("Use the Lean 4.37.1 release")
    packages = json.loads((HERE / "dependencies.json").read_text())
    pins = json.loads((HERE / "archives.json").read_text())
    extract(pins["project"], work, work / "external", pins["sha256"])
    overrides = [extract(p, work, work / "packages" / p["name"], pins["sha256"]) for p in packages]
    cwd = work / "packages/mathlib"
    manifest = json.loads((cwd / "lake-manifest.json").read_text())
    if manifest["packages"] != packages[1:]:
        raise ValueError("dependency mismatch")
    config = work / "overrides.json"
    config.write_text(json.dumps(dict(version=manifest["version"], packagesDir=".lake/packages",
                                      packages=overrides[1:])))
    env = dict(os.environ, MATHLIB_CACHE_DIR=str(work / "cache"), LEAN_NUM_THREADS="6", TMPDIR=str(work))
    lake = ["lake", f"--packages={config}"]
    sp.run(lake + ["build", "cache"], cwd=cwd, env=env, check=True)
    for key in ("LEAN_PATH", "LEAN_SRC_PATH"):
        env[key] = sp.check_output(lake + ["env", "printenv", key], cwd=cwd, env=env, text=True).strip()
    sp.run([".lake/build/bin/cache", "get", "--repo=leanprover-community/mathlib4",
            "--cache-from=master", "--lake-cache=false", "Mathlib"], cwd=cwd, env=env, check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
