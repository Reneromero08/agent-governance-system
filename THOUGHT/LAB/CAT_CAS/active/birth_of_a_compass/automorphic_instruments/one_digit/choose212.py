"""Seal the measurement for each possible reply before reading any hidden weights or ratios.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh choose212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from unittest.mock import patch

from band212 import check, committed, finish, options, pins, require
from choose188 import blind_map
from choose210 import INPUTS, LENGTHS, SOURCES, forecast
from forecast212 import active, portion
import four208
from gas_boxes208 import SITES as RAW_SITES
from gas_gap208 import CUTS
from menu210 import CUTOFF, SITES, matrix, scores

K = tuple(range(4))
CODES = tuple(range(1, 8))
WITH_107 = 7
MENU = (4, 5, 6)
SRC = ("choose212.py", "forecast212.py", "menu210.py", "choose210.py", "edges.json",
       "ADVICE210.md", *SOURCES)


def partition(code):
    # For mask 7 reply zero denotes the length 28 and reply one the shorter lengths.
    require(type(code) is int and 0 <= code <= 7, "Unknown split")
    return [[k for k in K if code >> k & 1 == reply] for reply in range(1+(code != 0))]


def blockers(table):
    subsets = []
    for size in range(1, 5):
        for t in combinations(K, size):
            if any(set(b) <= set(t) for b in subsets):
                continue
            if not any(all(table[j][k] for k in t) for j in SITES):
                subsets.append(list(t))
    return subsets


def action(d, code):
    classes = partition(code)
    sites, values = [], []
    for group in classes:
        worst = [min(v[k] for k in group) for v in d]
        site = max(SITES, key=worst.__getitem__)
        sites.append(site)
        values.append(worst[site])
    by_length = [sites[(code >> k) & 1] for k in K]
    return dict(sites=sites, by_length=by_length, bound=str(min(values)),
                class_bounds=list(map(str, values)))


def design(d):
    require(len(d) == 7 and all(len(r) == 4 and min(r) >= 0 for r in d), "Site table")
    choices = [action(d, c) for c in (0, *CODES)]
    pair = max(combinations(SITES, 2), key=lambda m: scores(d, m)[2])
    best = max(CODES, key=lambda c: Q(choices[c]["bound"]))
    bad = blockers([[v >= CUTOFF for v in r] for r in d])
    for code, selection in enumerate(choices):
        legal = not any(len({code >> k & 1 for k in group}) == 1 for group in bad)
        require(legal == (Q(selection["bound"]) >= CUTOFF), "Message inconsistency")
    require(partition(WITH_107) == [[3],[0,1,2]], "Final prime")
    return dict(choices=choices, code=best, pair=list(pair), blockers=bad,
                pair_score=str(scores(d, pair)[2]), three_score=str(scores(d, MENU)[2]))


def batch(rows):
    valid = [r["design"]["choices"] for r in rows if r is not None]
    require(valid, "No site forecasts")
    worst = [min(Q(q[c]["bound"]) for q in valid) for c in (0, *CODES)]
    return dict(code=max(CODES, key=worst.__getitem__), values=list(map(str, worst)), available=len(valid))


def one(job):
    if job is None:
        return None
    record = forecast(*job)
    if record is None:
        return None
    plan = design(matrix(record))
    require(plan["choices"][0]["sites"] == [record["maximin"]], "Other single-site rule")
    return dict(**record, design=plan)


def collect(args):
    data = {s: check(s+".json") for s in INPUTS}
    require(data["predictions"]["points"] == data["extension"]["points"] ==
            [[x/2, t] for x, t in RAW_SITES[1:]] and CUTS == (11,25,27,28), "Observation order")
    ids = active()
    with patch.object(four208, "check", lambda name: portion(name, ids)):
        _, cells = four208.prepare()
    bank = dict(zip(ids, cells, strict=True))
    jobs = [(*row, bank[i]) if i in bank else None for i, row in enumerate(zip(
            data["eleven"]["packets"], data["predictions"]["rows"]["fixed"],
            *(data[k]["rows"] for k in ("extension", "four", "fifth")), strict=True))]
    return blind_map(one, jobs, args)


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    committed("eleven", "search", "edges", "predictions", "extension", "four")
    src = pins(*SRC)
    rows = collect(args)
    pick = batch(rows)
    for name, key in (("one", 0), ("107", WITH_107), ("batch", pick["code"]), ("packet", None)):
        passed = sum(Q(r["design"]["choices"][key if key is not None else r["design"]["code"]]["bound"])
                     >= CUTOFF for r in rows if r)
        print("Point prediction", name, passed, "of", len(rows))
    print("Batch mask", pick["code"], "per packet", Counter(r["design"]["code"] for r in rows if r))
    print("Three", sum(Q(r["design"]["three_score"]) >= CUTOFF for r in rows if r),
          "predicted obstructions", [(i, r["design"]["blockers"]) for i, r in enumerate(rows)
                                       if r and r["design"]["blockers"]])
    finish("choices.json", src, args.write, rows=rows, batch=pick, masks=[partition(c) for c in (0,*CODES)],
           sites=RAW_SITES[1:], lengths=LENGTHS, fixed=WITH_107, menu=MENU,
           scope="Forecasts only. A fixed external bit, a batch question and an individual question have "
           "different costs. Both replies are frozen before any comparison.")


if __name__ == "__main__":
    run(options(__doc__))
