"""Compare a fresh 4.37.1 replay with the recorded audit, excluding elapsed time."""
import json
from pathlib import Path
import sys

from rebuild import HERE, digest


def compare(actual, expected):
    for record in [actual, expected]:
        record["independent"].pop("seconds")
    drift = [k for k in sorted(actual.keys() | expected.keys())
             if k not in actual or k not in expected or actual[k] != expected[k]]
    if drift:
        raise ValueError("replay mismatch: " + ", ".join(drift))
    for name, sha in expected["file_sha256"].items():
        if digest((HERE / name).read_bytes()) != sha:
            raise ValueError("source drift: " + name)
    print(actual["files"], "modules,", actual["independent"]["declarations"], "declarations matched")


if __name__ == "__main__":
    compare(json.loads(Path(sys.argv[1]).read_text()), json.loads((HERE / "receipt.json").read_text()))
