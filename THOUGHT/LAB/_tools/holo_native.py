"""Run both native full audits and bind each result to the reviewed cartridge bytes."""
import argparse
from collections import Counter
from pathlib import Path

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs

INDEX = "_tools/holo_native_sources.json"
PIN = "e2e8add69940666de71d0b83e7d45b9f4bcd371c35f727d9323898f37e16043b"


def registry():
    return decode(inputs(lab_root(), {INDEX: PIN})[INDEX])


def verify(build):
    from _lib.verification.holo import audit, readers

    catalog = registry()
    with readers(catalog["readers"], build) as native:
        return {name: audit(lab_root(), name, magic, digest, native)
                for name, (magic, digest) in catalog["files"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    results = verify(parser.parse_args().build_dir)
    for path, result in results.items():
        print(path, result["format"], result["sha256"], result["root"])
    print("Native full audits", dict(Counter(r["format"] for r in results.values())))
