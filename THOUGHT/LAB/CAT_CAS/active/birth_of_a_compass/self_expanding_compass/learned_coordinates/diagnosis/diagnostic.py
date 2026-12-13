"""Fit small trees to the outcomes of paired continuations using public matrices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from fractions import Fraction
from random import Random

from shared import HERE, ROOT, archive, check, digest, hashes, mode, retain
from editor import choose, reload, student, transform
from fit import public_only
from frames import independent
from geometry import envelope, open_record, transition
from labio import verified
from ledger import ident, legal, residual, span
from newblind import DECORRELATED
from pointer import scores
from relative import advantage
from relearn import basis, rotate
from trigger import TRAINED, draw

KIND = "compass.representation_diagnosis.v1"
RANK = ("rank", "capacity", "gap")
PASSIVE = RANK + ("lines", "buttons", "weight", "spread", "stable", "distinct", "presses")
COLUMNS = dict(rank=RANK, passive=PASSIVE, probe=PASSIVE+("removable",))
SOURCES = ("shared.py", "diagnostic.py", "PROTOCOL.md", "../SHA256SUMS",
           "../decorrelated.holo", "../../student.holo", "../../SHA256SUMS")


def policies():
    trained = verified("relative_fit.json", TRAINED)
    reader = student((HERE/"student.holo").read_bytes())
    editor = advantage(scores(reload((ROOT/"decorrelated.holo").read_bytes(), DECORRELATED)))
    check(reader == trained["reader"] and editor == trained["decorrelated"]["table"], "Policy drift")
    return reader, editor


def practice():
    rng = Random(713001)
    for obs in public_only():
        n = obs["lines"]
        for k in (0, 2, 6):
            yield transform(obs, [rng.sample(range(n), 2) for _ in range(k)])
        columns = basis(n, rng)
        yield dict(lines=n, response=[rotate(v, columns) for v in obs["response"]])
    for k in range(3, 11):
        for _ in range(24):
            rows = basis(10, rng)[:9]
            rows.append(residual(rows, list(range(k-1))))
            rng.shuffle(rows)
            yield dict(lines=10, response=rows)


def features(obs, first):
    check(set(obs) == {"lines", "response"} and len(first) == 16, "Unexpected diagnostic input")
    r = obs["response"]
    weights = [v.bit_count() for v in r]
    dim = span(r)
    capacity = len(r) - dim
    rank = len(independent(obs, first))
    removable = sum(span(r[:i]+r[i+1:]) == dim for i in range(len(r)))
    return dict(rank=rank, capacity=capacity, gap=capacity-rank, lines=obs["lines"],
                buttons=len(r), weight=sum(weights), spread=max(weights)-min(weights),
                stable=sum(not residual(r, w) for w in first),
                distinct=len({legal(w, len(r)) for w in first}),
                presses=sum(map(len, first)), removable=removable)


def example(i, obs, reader, editor):
    first = draw(reader, obs, 7210000+i)
    x = features(obs, first)
    new, log = choose(editor, obs)
    a, b = (len(independent(obs, first+draw(reader, v, 7310000+i))) for v in (obs, new))
    return dict(x=x, fixed=a, edited=b, hit=int(b > a), edits=len(log["trace"]))


def fit(rows, fields, depth=0):
    n, hits = len(rows), sum(r["hit"] for r in rows)
    best = Fraction(hits**2, n)
    split = None
    if depth < 4:
        for field in fields:
            ordered = sorted(rows, key=lambda r: r["x"][field])
            left = 0
            for m, row in enumerate(ordered, 1):
                left += row["hit"]
                t = row["x"][field]
                if min(m, n-m) < 12 or ordered[m]["x"][field] == t:
                    continue
                gain = Fraction(left**2, m)+Fraction((hits-left)**2, n-m)
                if gain > best:
                    best = gain
                    split = field, t, ordered[:m], ordered[m:]
    if split is None:
        value = sum(32*(r["edited"]-r["fixed"])-r["edits"] for r in rows)
        return dict(samples=n, hits=hits, value=value, call=value > 0)
    field, cut, low, high = split
    return dict(field=field, cut=cut, low=fit(low, fields, depth+1), high=fit(high, fields, depth+1))


def predict(tree, x):
    path = []
    while "field" in tree:
        k = tree["field"]
        yes = x[k] <= tree["cut"]
        path.append([k, x[k], "<=" if yes else ">", tree["cut"]])
        tree = tree["low" if yes else "high"]
    return dict(path=path, probability=[tree["hits"]+1, tree["samples"]+2], call=tree["call"])


def encode(trees):
    return envelope(KIND, trees, [transition({}, trees, "fit_paired_continuations", 0)],
                    "predict benefit before editing")


def load(raw, key):
    trees = open_record(raw, key, KIND)
    check(set(trees) == set(COLUMNS) and encode(trees) == raw, "Wrong diagnostic package")
    return trees


def train(write):
    archive()
    before = hashes(*SOURCES)
    reader, editor = policies()
    matrices = list(practice())
    check(len(matrices) == 384, "Practice count")
    rows = [example(i, obs, reader, editor) for i, obs in enumerate(matrices)]
    trees = {key: fit(rows, fields) for key, fields in COLUMNS.items()}
    raw = encode(trees)
    check(load(raw, digest(raw)) == trees and before == hashes(*SOURCES), "Training drift")
    key = retain("diagnosis.holo", raw, write)
    record = dict(hashes={**before, "diagnosis.holo": key}, tables=[reader, editor],
                  inputs=ident(matrices), practice=rows, extra_shots=0)
    print("Frozen diagnostic", retain("practice.json", record, write), key, flush=True)
    print("Probe", trees["probe"])


if __name__ == "__main__":
    train(mode())
