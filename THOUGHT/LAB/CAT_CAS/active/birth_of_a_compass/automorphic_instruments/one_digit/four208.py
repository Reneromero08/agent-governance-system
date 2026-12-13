"""Forecast weights at 101 and 103, then test the withheld seventeenth extra pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B four208.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

import numpy as np

from band208 import check, finish, options, pins, require
from choose188 import blind_map, loan
from four_box208 import TARGETS, composite_cells, estimate, fifth, unpack
from predict208 import COLUMNS, OFFSETS, SITES, SRC, columns, design, model, shape

SCHEDULE = (*OFFSETS, 47, 49, 51, 53, 55, 57)
EARLY, LATE = (10, 11, 12, 13), (13, 14, 15, 16)
SOURCES = ("four208.py", "four_box208.py", "FOUR208.md", *SRC, "extension.json", "eleven.json")


def solve(job, size):
    extra = SCHEDULE[:size]
    _, y, m, n, floor = shape.system(job)
    require(len(y) == 35+size and design.LAST == 96, "Design")
    e = np.column_stack((n[:, :11], np.diag(floor)))
    op, _ = model.inverse(np.column_stack((m, n[:, 11:])), e)
    value = float((op@y)[-1])
    response = (op[8:]@e)[-1]
    row = np.r_[np.sqrt(3)*response[:11], response[11:]]
    r = job[1]
    u = np.r_[np.log(2*np.pi*41/r)+np.array(design.STEPS)/100, np.arange(12)/100,
              np.log(2*np.pi*47/r)+.06, np.log(2*np.pi*53/r)+np.array(SITES+extra)/100]
    h = np.exp(np.r_[u, -u])
    late = np.arange(104, 114)
    z = (2*np.pi*np.outer(h, late)).reshape(-1, 1)
    env = np.exp(-z*design.DECAY)
    env[:, [0, -1]] *= .5
    raw = np.sum(env*np.cos(r*design.T-z*design.SHIFT), axis=1)
    more = design.both(raw.reshape(len(h), len(late))*(h[:, None]**1.5*late/192))
    tail = np.r_[op[-1]@columns(r, extra), op[-1]@more]
    return dict(pairs=len(y), row=row.tolist(), tail=tail.tolist(), value=value)


def observe(jobs, i, args):
    sites = SITES+SCHEDULE[:i]
    with patch.multiple(model, TARGETS=COLUMNS, kernel=lambda u, r: shape.append(u, r, sites)):
        return blind_map(lambda x: solve(x, i), jobs, args)


def prepare():
    packets = check("eleven.json")["packets"]
    first = check("predictions.json")["details"]
    jobs, cells = [], []
    for packet, detail in zip(packets, first, strict=True):
        a = detail["estimates"]["six"]["raw"]
        public, _ = loan([v/1e6 for v in packet])
        jobs.append((public, a[4], a[0]))
        cells.append(composite_cells(packet, a))
    return jobs, cells


def predict(args):
    src = pins(*SOURCES)
    jobs, cells = prepare()
    baseline = check("extension.json")["rows"]
    rows = [dict(fits={}) for _ in jobs]
    for i in range(10, 17):
        values = observe(jobs, i, args)
        for record, prev, v in zip(rows, baseline, values, strict=True):
            if i <= 11:
                old = prev["fits"][str(i)]
                require(v["pairs"] == old["pairs"] and v["value"] == old["values"]["89"] and
                        v["row"] == old["row"] and v["tail"][:7] == old["tail"], "Old reading changed")
            record["fits"][str(i)] = v
        print("Extra pairs", i, "readings", len(values), flush=True)
    for row, c in zip(rows, cells, strict=True):
        for k, indices in (("early", EARLY), ("late", LATE)):
            row[k], _ = estimate([unpack(row["fits"][str(i)], c) for i in indices])
    for key in ("early", "late"):
        ok = [r[key] for r in rows if r[key]]
        print(key, len(ok), "max radii",
              {k: max((float(Q(d[str(k)]["radius"])) for d in ok), default=None) for k in TARGETS})
    finish("four.json", src, args.write, rows=rows, early=EARLY, late=LATE, schedule=SCHEDULE,
           scope="Additional blind targets on a previously graded numerical panel. No new prime inputs.")


def hold(args):
    src = pins(*SOURCES, "four.json")
    jobs, cells = prepare()
    data = check("four.json")
    require(tuple(data["late"]) == LATE and tuple(data["schedule"]) == SCHEDULE, "Placement")
    out = []
    for row, c, reading in zip(data["rows"], cells, observe(jobs, 17, args), strict=True):
        fit, bounds = estimate([unpack(row["fits"][str(i)], c) for i in LATE])
        require(fit == row["late"], "Unsealed fit")
        out.append(dict(reading=reading, test=fifth(unpack(reading, c), fit, bounds)))
    print("Fifth withheld", sum(bool(v["test"] and v["test"]["inside"]) for v in out), "of", len(out))
    finish("fifth.json", src, args.write, rows=out, scope="Same packet, one unused extension of the design.")


if __name__ == "__main__":
    opt = options(__doc__, ("predict", "hold"))
    (predict if opt.stage == "predict" else hold)(opt)
