"""Check all eight vertex inequalities with exact rationals before grading a blend.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B hull200.py choose --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from statistics import median

from band200 import TARGETS, check, finish, options, pins, require
from choose188 import blind_map
from guard200 import LINKS
from mixture200 import dot, value
from score198 import align, stats

SRC = ("hull200.py", "HULL200.md", *LINKS, "choices.json")


def solve(matrix):
    """Rational elimination. A singular support is tested on its smaller faces."""
    n = len(matrix)
    for j in range(n):
        pivot = next((i for i in range(j, n) if matrix[i][j]), None)
        if pivot is None:
            return None
        matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
        a = matrix[j][j]
        matrix[j][j:] = [v/a for v in matrix[j][j:]]
        for i in range(j+1, n):
            c = matrix[i][j]
            if c:
                matrix[i][j:] = [x-c*y for x, y in zip(matrix[i][j:], matrix[j][j:], strict=True)]
    result = [Q(0)]*n
    for j in reversed(range(n)):
        result[j] = matrix[j][-1]-dot(matrix[j][j+1:n], result[j+1:])
    return result


def margins(gram, weights):
    require(sum(weights.values()) == 1 and all(w > 0 for w in weights.values()), "Bad weights")
    products = {k: sum(v[j]*u for j, u in weights.items()) for k, v in gram.items()}
    norm = sum(products[j]*u for j, u in weights.items())
    return norm, {k: x-norm for k, x in products.items()}


def least(gram):
    labels = sorted(gram)
    for size in range(1, len(labels)+1):
        for support in combinations(labels, size):
            mat = [[gram[j][k] for k in support]+[Q(-1), Q(0)] for j in support]
            mat.append([Q(1)]*size+[Q(0), Q(1)])
            result = solve(mat)
            if not result or min(result[:-1]) <= 0:
                continue
            w = dict(zip(support, result[:-1], strict=True))
            norm, gaps = margins(gram, w)
            if min(gaps.values()) >= 0:
                require(norm == result[-1] and all(gaps[k] == 0 for k in support), "Nonstationary")
                return w, norm, gaps
    raise ValueError("Uncertified convex minimum")


def certificate(row, key):
    rows = {v["step"]: tuple(map(Q, v["directions"][key])) for v in row["records"]}
    gram = {i: {j: dot(u, v) for j, v in rows.items()} for i, u in rows.items()}
    p = row["choices"]["pair"][key]
    t = Q(p["t"])
    a = p["steps"]
    pair = {a[0]: Q(1)} if len(a) == 1 else {a[0]: 1-t, a[1]: t}
    start, before = margins(gram, pair)
    w, final, gaps = least(gram)
    require(0 <= final <= start and (final < start) == (min(before.values()) < 0), "Improvement criterion")
    return dict(weights={str(k): str(v) for k, v in w.items()}, pair=float(start), risk=float(final),
                violations=[k for k in sorted(before) if before[k] < 0], minimum_gap=str(min(gaps.values())),
                strict=final < start)


def pick(row):
    return {k: certificate(row, k) for k in TARGETS} if row["valid"] else None


def choose(args):
    src = pins(*SRC)
    rows = blind_map(pick, check("choices.json")["rows"], args)
    for k in TARGETS:
        print(k, Counter(len(v[k]["weights"]) for v in rows if v), sum(v[k]["strict"] for v in rows if v))
    finish("hull.json", src, args.write, rows=rows)


def score(write):
    src = pins(*SRC, "hull.json", "predictions.json", "catalogue.json", "eleven.json")
    params = check("choices.json")["rows"]
    decisions = check("hull.json")["rows"]
    data = check("predictions.json")["details"]
    ordered = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    scores = []
    for pick_row, h, saved, f in zip(params, decisions, data, ordered, strict=True):
        fits = {int(k): v for k, v in saved["fits"].items()}
        row = dict(index=f["index"], defined=h is not None)
        paid = {20}
        if h:
            for k, field, target in (("r", "r", f["second_r"]), ("w", "inferred", f["second"][36])):
                values = {j: z[field] for j, z in fits.items()}
                weights = {int(j): Q(v) for j, v in h[k]["weights"].items()}
                mix = float(sum(v*Q(values[j]) for j, v in weights.items()))
                old = value(pick_row["choices"]["pair"][k], values)
                paid.update(weights)
                row[k] = dict(original=abs(old-target), error=abs(mix-target),
                              prior=h[k]["pair"], risk=h[k]["risk"], strict=h[k]["strict"])
        row.update(fits=len(paid), evaluations=sum(fits[j]["evaluations"] for j in paid))
        scores.append(row)
    summary = {}
    for k, threshold in zip(TARGETS, (.0001, .01), strict=True):
        xs = [s[k] for s in scores if s["defined"]]
        n = len(xs)
        loss = {a: sum(t[a]**2 for t in xs)/n for a in ("original", "error")}
        risk = {a: median(t[a] for t in xs) for a in ("prior", "risk")}
        summary[k] = dict(n=n, variance=risk, mse=loss, strict=sum(t["strict"] for t in xs),
                          before=stats([t["original"] for t in xs], threshold),
                          after=stats([t["error"] for t in xs], threshold),
                          wins=sum(t["error"] < t["original"] for t in xs),
                          losses=[s["index"] for s in scores if s["defined"] and
                                  s[k]["error"] > s[k]["original"]])
    print(summary, flush=True)
    finish("hull_scores.json", src, write, rows=scores, summary=summary,
           fits=sum(t["fits"] for t in scores), evaluations=sum(t["evaluations"] for t in scores),
           abstained=[s["index"] for s in scores if not s["defined"]])


if __name__ == "__main__":
    args = options(__doc__, ("choose", "score"))
    if args.stage == "choose":
        choose(args)
    else:
        score(args.write)
