"""Use a lane's pure build function with a common read-only replay entry point."""
import argparse
from pathlib import Path

from _lib.experiments.outputs import record
from _lib.verification import require_checks
from _refactor.local_paths import local_path


def run(root, output, build, *, check=True):
    require_checks()
    if type(check) is not bool or not output.endswith((".json", ".holo", ".png")):
        raise ValueError("Expected JSON, PNG or a sealed JSON cartridge")
    path = local_path(root, output, require_file=check)
    value = build(root)
    if output.endswith(".png"):
        value.record(path, check=check)
    else:
        record(path, value, check=check)
    return path


def main(module, output, build, argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--capture", action="store_true", help="first capture into a new file only")
    args = parser.parse_args(argv)
    path = run(Path(module).absolute().parent, output, build, check=not args.capture)
    print("Captured" if args.capture else "Verified", path.name)
