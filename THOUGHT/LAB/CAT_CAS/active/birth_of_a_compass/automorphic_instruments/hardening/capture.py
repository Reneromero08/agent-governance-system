"""Freeze the complete level-one panel selected from release metadata.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from inputs import PRIMES, RANGES, encode, require

PANEL = HERE / "panel.json"


def extract(source):
    parent = json.loads((HERE.parent / "inputs.json").read_bytes())
    ranges = [(source / name).read_bytes() for name in RANGES]
    digests = [sha256(x).hexdigest() for x in ranges]
    require(digests == parent["range_sha256"], "Source slices differ from original release slices")
    require([len(x) for x in ranges] == [1<<20,15<<20,8<<20], "Unexpected input ranges")
    lines = b"".join(ranges).splitlines()
    level_one = []
    finished = False
    for line in lines[:-1]:
        label, lvl, spectral, parity, _, raw = line.split(b":",5)
        if lvl != b"1":
            finished = True
            continue
        require(not finished, "Level-one records must form a prefix")
        idx = int(label.split(b".")[3])
        level_one.append((idx, Decimal(spectral.decode()), int(parity), line, raw))
    require(finished and len(level_one) == 2202, "Incomplete level-one slice")
    require(sorted(row[0] for row in level_one) == list(range(1,2203)), "Unexpected index sequence")
    panel = []
    for idx, r, parity, line, raw in sorted(level_one):
        if parity != 1 or not 20 <= r < 30:
            continue
        numeric = json.loads(raw,parse_float=Decimal)
        require(len(numeric) == 1000 and numeric[0] == 1, "Invalid coefficient vector")
        panel.append(dict(index=idx, r=float(r), coefficients=[float(x) for x in numeric[:47]],
                          input_sha256=sha256(line).hexdigest()))
    require(len(panel) == 14 and not {f["index"] for f in panel} & {f["index"] for f in parent["forms"]},
            "Unexpected holdout designation")
    return dict(source=parent["arithmetic_release"], prefixes=digests,
                level_one_rows=len(level_one), primes=PRIMES, forms=panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = encode(extract(args.source))
    if args.write:
        PANEL.write_bytes(result)
    require(PANEL.read_bytes() == result, "Held-out input differs")
    print("Held-out input SHA-256", sha256(result).hexdigest())
