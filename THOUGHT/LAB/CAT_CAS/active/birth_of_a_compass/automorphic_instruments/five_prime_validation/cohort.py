"""Capture the frozen observation packets and separate reference inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Context, Decimal
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from inputs import DATA, PRIMES, RANGES, REFERENCE_ZEROS, TABLES, encode, hash_bytes, require

PREDICT = HERE / "fixture.json"
REFERENCE = HERE / "reference_inputs.json"
ARCHIVE_INDICES = (1,2,4,5)
PUBLISHED_FOURTH = {1:"25.7999235601013",2:"23.6900118314732",
                    4:"23.0939623051538",5:"22.3497093300588"}
PARENT = HERE.parent / "hardening" / "panel.json"
ARCHIVE_CONTEXT = Context(prec=60)


def level_one(source, digests):
    chunks = [(source / path).read_bytes() for path in RANGES]
    require(digests == [hash_bytes(chunk) for chunk in chunks], "Catalogue slice hashes changed")
    rows = b"".join(chunks).splitlines()
    records = []
    for row in rows[:-1]:
        label, level, r, odd, fricke, values = row.split(b":",5)
        if level == b"1":
            index = int(label.split(b".")[3])
            records.append((index,r.decode("ascii"),int(odd),fricke,values,hash_bytes(row)))
    require(sorted(row[0] for row in records) == list(range(1,2203)), "Incomplete level-one catalogue")
    return sorted(row for row in records if row[2] == 1 and 30 <= Decimal(row[1]) < 40)


def capture(source, reference):
    initial = json.loads(DATA.read_bytes())
    previous = json.loads(PARENT.read_bytes())
    selected = level_one(source, initial["range_sha256"])
    previous_ids = {r["index"] for r in initial["forms"] + previous["forms"]}
    require(len(selected) == 22 and previous_ids.isdisjoint(r[0] for r in selected),
            "Wrong holdout cohort")
    require(all(row[3] == b"1" for row in selected), "Unexpected Fricke sign")
    terms = 256
    primes = PRIMES[:5]
    rows = []
    for index,r,_,_,values,digest in selected:
        a = json.loads(values, parse_float=str, parse_int=str)
        require(len(a) == 1000 and Decimal(a[0]) == 1, "Bad coefficient table")
        row = dict(index=index, r=r, row_sha256=digest)
        if reference:
            row["coefficients"] = a[:terms]
        else:
            row["weights"] = [a[p-1] for p in primes]
        rows.append(row)
    report = dict(forms=rows, source=initial["arithmetic_release"],
                  prefix_sha256=initial["range_sha256"])
    if reference:
        controls = []
        for k in ARCHIVE_INDICES:
            entry = next(f for f in initial["forms"] if f["index"] == k)
            require(entry["archive_file"] in TABLES, "Unknown benchmark archive row")
            raw = (source / entry["archive_file"]).read_bytes()
            require(hash_bytes(raw) == entry["archive_sha256"], "Benchmark source changed")
            r = re.search(rb"^R=\s*([-.\d]+)", raw, re.M)[1].decode("ascii")
            coeff = re.findall(rb"^\s*C\[(\d+)\]=\s*(\S+)", raw, re.M)[:terms]
            require([int(i) for i,_ in coeff] == list(range(1,terms+1)), "Incomplete benchmark row")
            controls.append(dict(index=k, r=str(Decimal(r).normalize(ARCHIVE_CONTEXT)),
                coefficients=[str(Decimal(a.rstrip(b";").decode("ascii")).normalize(ARCHIVE_CONTEXT))
                              for _,a in coeff],
                published=[str(x) for x in REFERENCE_ZEROS[k]]+[PUBLISHED_FOURTH[k]],
                row_sha256=entry["archive_sha256"]))
        report["benchmark"] = controls
        report["benchmark_source"] = initial["archive"]
    else:
        report["primes"] = primes
    return report



def record(path, data, write):
    raw = encode(data)
    if write:
        path.write_bytes(raw)
    require(path.read_bytes() == raw, f"Replay differs for {path.name}")
    print(path.name, hash_bytes(raw), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=("predict","reference"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    reference = args.view == "reference"
    record(REFERENCE if reference else PREDICT,capture(args.source,reference),args.write)
