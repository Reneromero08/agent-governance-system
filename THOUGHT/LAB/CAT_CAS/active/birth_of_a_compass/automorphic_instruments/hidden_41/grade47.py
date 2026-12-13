"""Grade the post hoc solve of three unknown coefficients without clipping.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade47.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from decimal import Decimal as D
import numpy as np

from base41 import BANDS, KNOWN, P, check, finish, folder, load, options, pins, require

KEYS = ("x41", "x43", "x47")


def labels(k, extra):
    generated = k not in KNOWN
    if generated:
        more = {r["index"]: r for r in extra[k]}
    table = load(folder(k)+("candidates.json" if generated else "reference_inputs.json"))["forms"]
    out = {}
    for t in table:
        key = t["index"]
        a = t["first"] if generated else t["coefficients"]
        prefix = tuple(format(float(a[p-1]), ".6f") for p in P)
        require(prefix not in out, "Duplicate label")
        b = t["second"] if generated else a
        z = more[key]["second"]["value"] if generated else b[46]
        out[prefix] = key, (b[40], b[42], z), bool(generated and more[key]["flagged"])
    return out


def grade(k, panel, inputs, extra):
    table = labels(k, extra)
    out = []
    for x, f in zip(inputs, panel, strict=True):
        index, abc, flag = table.pop(tuple(format(float(a), ".6f") for a in x))
        delta = [abs(D(str(v))-D(str(w))) for v, w in zip(f["raw"], abc, strict=True)]
        out.append(dict(index=index, errors=list(map(float, delta)), flagged=flag,
                        misses=[p for p, d in zip(KEYS, delta, strict=True) if d > D(".01")]))
    require(not table, "Unmatched labels")
    return out


def summarize(rows):
    gaps = np.array([r["errors"] for r in rows])
    return dict(n=len(rows), all_three=sum(not r["misses"] for r in rows),
                flagged=sum(r["flagged"] for r in rows),
                within=[sum(a not in r["misses"] for r in rows) for a in KEYS],
                mean=np.mean(gaps, axis=0).tolist(), maximum=np.max(gaps, axis=0).tolist())


def run(write):
    files = ("third.json", "prefixes.json", "labels47.json")
    frozen = pins("grade47.py", "EXTENSION.md", *files,
                  *(folder(k)+("reference_inputs.json" if k in KNOWN else "candidates.json")
                    for k in BANDS))
    third, prefixes, extra = (check(f)["panels"] for f in files)
    rows = {k: grade(k, third[k], prefixes[k], extra) for k in BANDS}
    summary = {k: summarize(v) for k, v in rows.items()}
    groups = {name: summarize([r for k in group for r in rows[k]]) for name, group in
              (("published", KNOWN), ("generated", [k for k in BANDS if k not in KNOWN]),
               ("all", BANDS))}
    for k, v in groups.items():
        print(k, v)
    finish("grade47.json", frozen, write, rows=rows, summary=summary, groups=groups)


if __name__ == "__main__":
    run(options(__doc__).write)
