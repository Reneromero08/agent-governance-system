"""Record outward-rounded arithmetic columns separately from proposal and grading.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from design import HERE, R, BANK, receipt, check
from spatial import measure

UNIT = 1 << 92


def cell(x):
    m = (x.mid()*UNIT+R(1)/2).floor().unique_fmpz()
    check(m is not None and abs(x*UNIT-R(m)) <= 1, ("cell", x))
    return int(m)


def load():
    data = json.loads((HERE/"columns.json").read_text())
    check(data["unit"] == UNIT, "unit")
    return [[[R(v, 1)/UNIT for v in row] for row in group["encoded"]] for group in data["fields"]]


if __name__ == "__main__":
    prime = json.loads((HERE/"forecast.json").read_text())["prime"]
    out = []
    for d in BANK:
        cols, row = measure(d, prime)
        print(row, flush=True)
        row["encoded"] = [[cell(x) for x in col] for col in cols]
        out.append(row)
    receipt("columns.json", dict(unit=UNIT, fields=out))
