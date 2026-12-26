"""Run a frozen Compass script with its recorded relative paths on Linux.

From the Lab: python3 -B -m _tools.compass_run geometry_of_knowability run.py --check
For a study's tests use <study> -m unittest -q test_module. This entry point
is for old scripts that hash their own source and use pre-move relative paths.
New code uses CAT_CAS._lib.compass_paths directly.

Only the child sees the recorded directory names. Its read-only mounts use the
actual files in studies/ on disk. With AGS_LAB_SCRATCH set, only a dedicated
temporary directory in that allocation is writable. Use trusted scripts only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import os
import shutil
import sys
import tempfile

from CAT_CAS._lib.compass_paths import HOME, TOPIC, study

LAB = HOME.parents[2]


def bindings():
    # Expose the runtime and explicit lab dependencies. Keep the repository
    # index, the user's home and unrelated research out of the replay process.
    for name in ("/usr", "/bin", "/lib", "/lib64", "/etc", "/sys/devices/system/cpu"):
        path = Path(name)
        if path.exists():
            yield path, path
    runtime = Path(sys.prefix)
    if not runtime.is_relative_to("/usr"):
        yield runtime, runtime
    for name in ("_lib", "_refactor", "_tools", "FORMALGEN", "EIGEN_HOLO", "CAT_CAS/_lib",
                 "CAT_CAS/active/birth_of_a_distinction"):
        yield LAB / name, LAB / name
    for path in sorted(HOME.iterdir()):
        if path.name.startswith((".", "__")) or path.name == "00_Browse":
            continue
        if path.name in TOPIC:
            raise ValueError(f"Stale flat study: {path}")
        yield path, path
    for key in sorted(TOPIC):
        yield HOME / study(key), HOME / key


def archived_formalgen(folder, elan):
    """Bind only verified blobs for the two archived FormalGen environments."""
    from _lib.runtime.guest import scratch_parent
    from _refactor.compass_auditors import (AUDITOR, CASES, git, pins, proof_modules, tree)

    if folder in CASES:
        modules = [row.split() for row in proof_modules()]
    elif folder == "self_expanding_compass":
        revision = "777dd0f6eee07e30f476311c196e0259e7b3c6c9"
        files = tree(revision)
        digest = hashlib.sha256(git("cat-file", "blob", files[AUDITOR])).hexdigest()
        for name in ("decisions.json", "frame_decisions.json", "mixed_decisions.json"):
            if pins(json.loads((HOME / folder / name).read_bytes()))[AUDITOR] != digest:
                raise ValueError(f"Different auditor in {name}")
        modules = [("FORMALGEN/" + path, oid) for path, oid in files.items()
                   if re.fullmatch(r"formalgen/\w+\.py", path)]
    else:
        raise ValueError("No archived FormalGen profile for this study")
    lean = elan / "toolchains/leanprover--lean4---v4.35.0/bin/lean"
    if "version 4.35.0," not in subprocess.check_output([lean, "--version"], text=True):
        raise ValueError("Archived proofs require Lean 4.35.0")
    work = Path(tempfile.mkdtemp(prefix="compass-proofs-", dir=scratch_parent()))
    opts = ["--setenv", "THOUGHT_LEAN_BIN", str(lean)]
    for dest, oid in modules:
        source = work / oid
        if not source.exists():
            source.write_bytes(git("cat-file", "blob", oid))
        if git("hash-object", str(source)).decode().strip() != oid:
            raise ValueError(f"Changed archived module: {dest}")
        opts += ["--ro-bind", str(source), str(LAB / dest)]
    return opts


def command(folder, args, *, archived=False):
    program = shutil.which("bwrap")
    if not program:
        raise RuntimeError("Frozen replay needs Linux bubblewrap (bwrap)")
    parts = Path(folder).parts
    if (not parts or ".." in parts or parts[0] not in (*TOPIC, "self_expanding_compass",
            "knowability_reports", "automorphic_instruments", "knowability_engine",
            "neon_compass_aids", "knowability_bridge", "verification")):
        raise ValueError(f"Unknown study: {folder}")
    current = HOME / study(folder)
    if not current.is_dir() or current.resolve() != current:
        raise ValueError(f"Invalid replay directory: {folder}")
    if not args or any(a in ("--write", "--train") for a in args):
        raise ValueError("Supply a read-only replay or test command")
    cmd = [program, "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev",
           "--clearenv", "--setenv", "PATH", os.defpath, "--setenv", "LC_ALL", "C.UTF-8",
           "--setenv", "PYTHONPATH", str(LAB), "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    for source, dest in bindings():
        if not source.exists() or (source.is_relative_to(HOME) and source.resolve() != source):
            raise ValueError(f"Invalid replay input: {source}")
        cmd += ["--ro-bind", str(source), str(dest)]
    elan = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    for version in ("4.35.0", "4.37.1"):
        tc = elan / "toolchains" / f"leanprover--lean4---v{version}"
        if (tc / "bin/lean").is_file():
            cmd += ["--ro-bind", str(tc), str(tc), "--setenv", "ELAN_HOME", str(elan)]
    if archived:
        cmd += archived_formalgen(folder, elan)
    if os.environ.get("AGS_LAB_SCRATCH"):
        from _lib.runtime.guest import scratch_parent
        scratch = tempfile.mkdtemp(prefix="compass-replay-", dir=scratch_parent())
        cmd += ["--bind", scratch, scratch, "--setenv", "TMPDIR", scratch]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if key in os.environ:
            cmd += ["--setenv", key, os.environ[key]]
    return cmd + ["--chdir", str(HOME / folder), "--", sys.executable, "-B", *args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-formalgen", action="store_true",
                        help="Use the verified historical auditor for a supported frozen study")
    parser.add_argument("study")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = command(args.study, args.command, archived=args.archived_formalgen)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
