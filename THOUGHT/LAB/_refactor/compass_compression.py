"""Compare pooled Compass replies with the published observer on identical sensor tapes.

Run with the Lab NumPy environment: python -IB _refactor/compass_compression.py --check
The experiment reads only the published paid diagnostic and its predecessors.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import gcd, sqrt
from pathlib import Path
from statistics import stdev
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
REPAIR = LAB / "CAT_CAS/active/birth_of_a_compass/repair_geometry"
sys.path[:0] = [str(REPAIR), str(HERE), str(LAB)]
from _lib.modular_rank import rank_mod
from clock_spectrum import profile
import blind_maps as bm
import freeze_repair as freeze
import learner_repair as learner
import score_repair as score
from repair_source import check, journal, read, rows, source_hashes

RESULTS = HERE / "compass_compression.json"
# Independent from the published panels 0..31 and paid calibration 32..47.
FRESH = range(1_200_000, 1_200_128)
LOCKS = {
    "frozen.json": "d05677e3e83445201160d1aa16d9bbdc9ccd17b66ea92a82e1ad5fbf4fd0bcc4",
    "score_repair.py": "3a07f9818bc66453ae19db21a1440bca7b3ee040da731b5153c604d793d5d174",
    "scores.json": "08dc6154303fae50a94b7ea21ab8ddc33d8ccb0702f4170f07235a02b323bbdc",
}


def verify():
    check(source_hashes(REPAIR, LOCKS) == LOCKS, "Published diagnostic changed")
    for file in ("frozen.json", "geometry.json"):
        pins = read(file)["hashes"]
        check(source_hashes(REPAIR, pins) == pins, "Input drift in " + file)


def classes(keys):
    ids = {}
    return np.array([ids.setdefault(tuple(k), len(ids)) for k in keys], dtype=np.uint16)


def proportional(a):
    # b is positive. Primitive integer rows identify exactly equal J/b.
    def primitive(row):
        divisor = gcd(*row)
        return tuple(int(v)//divisor for v in row)

    return classes(primitive(row) for row in a)


def response_groups(model):
    # Nothing from the private chart. Non-images all get the same zero row.
    images = bm.image_table(11, model.family)[model.action]
    labels, _, changes = bm.response(images, model.basis)
    clean = np.zeros((len(model.a), model.dim), dtype=np.int64)
    clean[labels] = changes
    ids = classes(clean)
    check(ids.max() < 256, "Response classes exceed one byte")
    return ids.astype(np.uint8)


def pool(a, ids):
    result = np.zeros((int(ids.max())+1, a.shape[1]), dtype=object)
    np.add.at(result, ids, a)
    check(np.array_equal(result.sum(axis=0), a.sum(axis=0)), "Lost probability")
    return result


class Lookup:
    """Translate the detector's thresholded word once per table lookup."""
    def __init__(self, ids, table):
        self.ids = ids
        self.table = table

    def __getitem__(self, word):
        return self.table[self.ids[word]]


def compress(model, exact):
    ids = proportional(model.a) if exact else response_groups(model)
    a = pool(model.a, ids)
    check(len(a) == (507 if exact else 34), "Unexpected number of classes")
    check(rank_mod(a[:, 1:]) == model.dim == 11, "Rank loss")
    inc = learner.increments(a, model.den)
    if exact:
        check(np.array_equal(model.a[:, 1:]*a[ids, 0, None], a[ids, 1:]*model.a[:, 0, None]),
              "Changed likelihood ratio")
        check(np.array_equal(inc[ids], model.inc), "Changed rounded update")
    return SimpleNamespace(action=model.action, dim=model.dim, sign=model.sign,
                           a=Lookup(ids, a), inc=Lookup(ids, inc))


def fisher(a):
    d = a[:, 1:].astype(float)
    return d.T @ (d / a[:, :1].astype(float))


def diagnostics():
    prior, _ = freeze.lower()
    model = learner.Instrument(prior)
    # Use the canonical chart only for the geometric control.
    ids = classes(profile(i, 11)[:-1] for i in range(2048))
    shape = pool(model.a, ids)
    check(len(shape) == 126 and bm.exact_rank(shape[:, 1:]) == 1, "Spacing control")
    whiten = np.linalg.inv(np.linalg.cholesky(fisher(model.a)))
    out = {}
    for exact in (True, False):
        pooled = compress(model, exact)
        a = pooled.a.table
        ratios = np.linalg.eigvalsh(whiten @ fisher(a) @ whiten.T)
        check(ratios[0] > 0.99 and ratios[-1] < 1 + 1e-10, "Unexpected information")
        out[str(len(a))] = dict(min_fisher=round(float(ratios[0]), 9),
                                max_fisher=round(float(ratios[-1]), 9),
                                index_plus_update_bytes=pooled.inc.ids.nbytes + pooled.inc.table.nbytes)
    out["2048"] = dict(update_bytes=model.inc.nbytes)
    out["126"] = dict(rank=1)
    return out


def forecasts(panels, archive=None):
    """Run all arms before scoring. Retain small forecasts, never write trial data."""
    records = []
    stamp = sha256()
    for p in panels:
        prior, _ = freeze.lower(*freeze.private(p), seed=p+1)
        model = learner.Instrument(prior)
        exact, small = compress(model, True), compress(model, False)
        chart = []
        for slot in range(len(score.TYPES)):
            actions = freeze.settings(model, p, slot)["designed"]
            full, same, approx = [freeze.session(m, p, slot, actions) for m in (model, exact, small)]
            if archive is not None:
                check(full == archive[p, slot], "Published forecast did not replay")
            check(full == same, "Exact observer diverged")
            for end in ("256", "2048"):
                for key in ("n", "charged", "path", "tape"):
                    check(full[end][key] == approx[end][key], "Unpaired trial")
            stamp.update(journal([p, slot, full, same, approx]))
            chart.append((slot, full, approx))
        transform = score.physical_coordinates(p, model.family, model.basis)
        records.extend((p, slot, transform, full, approx) for slot, full, approx in chart)
    return records, stamp.hexdigest()


def evaluate(panels, archive=None):
    records, stamp = forecasts(panels, archive)
    pairs = defaultdict(list)
    for p, slot, transform, full, approx in records:
        kind, bias = score.secret(p, slot)
        for end in ("256", "2048", "stopped"):
            pair = []
            for arm in (full, approx):
                obs = arm[end]
                estimate = transform @ np.array(obs["weights"], dtype=np.int64)
                best, gain = score.price(bias*(learner.Q//2), estimate)
                pair.append((obs["n"], obs["alarm"], obs["informative"], best, gain))
            pairs[kind, end].append(pair)
    check(len(pairs) == 3*len(score.TYPES), "Incomplete comparison")
    result = {}
    for (kind, end), data in sorted(pairs.items()):
        check(len(data) == len(panels), "Missing case")
        baseline, small = [score.summary(block) for block in zip(*data)]
        if archive is not None:
            check(baseline == read("scores.json")["cases"][kind]["designed"][end], "Score mismatch")
        delta = [b[-1]-a[-1] for a, b in data]
        result.setdefault(kind, {})[end] = {
            "full_and_exact": baseline, "compressed": small,
            "paired_mean": round(float(sum(delta)/len(delta)), 15),
            "paired_se": round(stdev(delta)/sqrt(len(delta)), 15),
            "wins": sum(d > 0 for d in delta), "ties": sum(d == 0 for d in delta),
        }
    return dict(panels=[panels.start, panels.stop-1], forecasts_sha256=stamp,
                sessions=len(records), cases=result)


def run():
    verify()
    archive = {(r["panel"], r["slot"]): r["arms"]["designed"] for r in rows("forecasts.jsonl")}
    check(len(archive) == 192 and len(score.HELD) == 1254, "Unexpected coverage")
    out = dict(sources=LOCKS, geometry=diagnostics(),
               replay=evaluate(range(32), archive), fresh=evaluate(FRESH))
    verify()
    return json.dumps(out, sort_keys=True, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the recorded results")
    args = parser.parse_args()
    text = run()
    if args.check:
        check(text == RESULTS.read_text(), "Benchmark receipt drift")
        print("Matched all paired forecasts and scores.")
    else:
        print(text, end="")
