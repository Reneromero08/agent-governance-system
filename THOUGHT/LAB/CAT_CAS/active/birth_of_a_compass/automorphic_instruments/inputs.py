"""Capture a bounded excerpt of two public numerical archives.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DATA = HERE / "inputs.json"
IDS = (1, 2, 4, 5, 6, 8, 10)
TABLES = ("coeff9", "coeff12", "coeff14", "coeff16", "coeff16a", "coeff18", "coeff19a")
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
RANGES = ("maass-first-megabyte.txt", "maass-next-15MiB.txt", "maass-final-8MiB.txt")
ARCHIVE_URL = "https://www2.math.uu.se/~ast10761/emaass/emaass.html"
RELEASE_URL = "https://doi.org/10.5281/zenodo.15490636"
ZERO_TABLE_URL = "https://arxiv.org/pdf/1703.08863#page=15"
REFERENCE_ZEROS = {
    1: [17.0249420759926, 19.3441154991815, 22.8261931283343],
    2: [5.10553130864728, 17.7442287880043, 22.0828833772350],
    4: [3.76470190452593, 8.44187034414965, 19.4483544500909],
    5: [4.07043016260804, 6.01471804932679, 11.9094970989896],
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def hash_bytes(data):
    return sha256(data).hexdigest()


def extract(folder):
    ranges = [(folder / name).read_bytes() for name in RANGES]
    require([len(a) for a in ranges] == [1<<20, 15<<20, 8<<20], "Wrong byte ranges")
    lines = b"".join(ranges).splitlines()
    by_id = {}
    for line in lines[:-1]:
        label, level, r, symmetry, fricke, values = line.split(b":", 5)
        if label.startswith(b"1.0.1.") and level == b"1" and symmetry == b"1":
            by_id[int(label.split(b".")[3])] = (r, fricke, values, line)
    rows = []
    for index, name in zip(IDS, TABLES, strict=True):
        raw = (folder / name).read_bytes()
        require(b"symmetryclass=1;" in raw, "Expected odd Maass form")
        r = Decimal(re.search(rb"^R=\s*([-.\d]+)", raw, re.M)[1].decode())
        matches = re.findall(rb"^\s*C\[(\d+)\]=\s*(\S+)", raw, re.M)
        wave = {int(i): Decimal(a.rstrip(b";").decode()) for i, a in matches}
        require(sorted(wave) == list(range(1, 456)), "Unexpected archive format")
        rd, fricke, coefficients, line = by_id[index]
        require(fricke == b"1", "Unexpected Fricke sign")
        data = json.loads(coefficients, parse_float=Decimal)
        require(len(data) == 1000 and data[0] == wave[1] == 1, "Unexpected normalization")
        error = max(abs(wave[i]-data[i-1]) for i in range(1, 48))
        parameter_difference = abs(r-Decimal(rd.decode()))
        require(max(error, parameter_difference) <= Decimal("0.0000005"),
                "Public data do not agree at six places")
        rows.append(dict(index=index, wave_parameter=float(r), wave=[float(wave[i])
                         for i in range(1, 48)], arithmetic_parameter=float(rd),
                         weights=[float(data[p-1]) for p in PRIMES],
                         zeros=REFERENCE_ZEROS.get(index), input_rounding=float(error),
                         parameter_rounding=float(parameter_difference),
                         archive_file=name, archive_sha256=hash_bytes(raw),
                         release_row_sha256=hash_bytes(line)))
    return dict(archive=ARCHIVE_URL, arithmetic_release=RELEASE_URL, reference=ZERO_TABLE_URL,
                primes=PRIMES, forms=rows, range_sha256=list(map(hash_bytes, ranges)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("managed_payload", type=Path)
    parser.add_argument("--write", action="store_true", help="Create the exact input excerpt")
    args = parser.parse_args()
    data = encode(extract(args.managed_payload))
    if args.write:
        DATA.write_bytes(data)
    require(DATA.read_bytes() == data, "Dataset excerpt changed")
    print(f"Seven checked odd forms. Input SHA-256 {hash_bytes(data)}")
