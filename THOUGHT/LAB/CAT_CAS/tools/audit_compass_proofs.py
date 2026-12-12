"""FRAME: calibration. Replay the five standalone Compass Lean receipts.

Only the pinned receipt declares which theorems must be present. Keep the
historical numerical checks separate, including Radical's table comparison.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from CAT_CAS._lib.compass_verification import proof


ROOT = Path(__file__).resolve().parents[1] / "active/birth_of_a_compass"
CASES = {
    "radical_readout": ("Radical", "1d8544e56c21e9793c15fae2acd2479372d83e8580116267be4ef5f377f6fd2f"),
    "selective_resolution": ("Resolution", "16886ab6c1db2a15357caff258b8181311ff0534a42d607e2cc4be597854500c"),
    "intervention_calibration": ("Calibration", "9ac622f006dd337d0d4177d6365c640ea4b4d7ee909cf2c81ce5534f4bb7dac6"),
    "shared_world": ("SharedWorld", "b5a0607eb62a6b7454ef0fd27ec1ee57420c08ed2704044c842fe468865b4856"),
    "new_measurements": ("Measurement", "001bfe4d54fcd6af63989488d536f2232284ce2016b68b41655db42e4462e1d5"),
}


def pinned(path, digest):
    if path.resolve() != path or not path.is_relative_to(ROOT):
        raise ValueError(f"Invalid proof path: {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed proof input: {path}")
    return raw


def check(name):
    namespace, digest = CASES[name]
    home = ROOT / name
    receipt = json.loads(pinned(home / "verification.json", digest))
    pinned(home / "verify.py", receipt["verifier"])
    source = home / f"{namespace}.lean"
    pinned(source, receipt["code"])
    if name == "radical_readout":
        pinned(home / "results.json", receipt["data"])
    expected = {f"{namespace}.{key}": axioms for key, axioms in receipt["dependencies"].items()}
    actual = proof(source, expected)
    if actual != dict(version=receipt["lean"], status=receipt["status"], dependencies=expected,
                      sha256=receipt["code"], lock_sha256=receipt["lock"]):
        raise ValueError(f"Kernel output differs from the frozen receipt: {name}")
    return len(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    for case in parser.parse_args().cases or CASES:
        if case not in CASES:
            parser.error(f"unknown case: {case}")
        print(f"{case} OK  {check(case)} theorems", flush=True)
