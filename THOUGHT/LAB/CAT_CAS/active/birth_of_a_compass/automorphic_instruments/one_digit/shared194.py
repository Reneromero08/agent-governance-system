"""Reweight a known system using the directions of coherent input errors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B shared194.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import log, pi, sqrt

import numpy as np

from band194 import TARGETS, P, check, finish, options, pins, require
from choose188 import blind_map, loan
from forecast194 import LINKS
from design import Q, STEPS, both, factor, kernel
from exchange188 import align
from loss188 import describe, dec
from grade188 import old

SOURCE = ("shared194.py", "SHARED194.md", "predictions.json", *LINKS)
METHODS = ("original", "radius", "four", "diagonal", "fixed", "shared")


def matrices(prefix, r, prior):
    coef, gradient = factor(prefix)
    require(Q[:4] == (41, 43, 47, 53), "Wrong column order")
    for p, value in zip(TARGETS, prior, strict=True):
        gradient[2*p-1, 0] += value
    u = log(2*pi*41/r)+np.array(STEPS)/100
    k, dr = kernel(u, r)
    h = both(k)
    response = h@coef
    d = both(dr)@(coef[:, :4]@np.r_[1., prior])
    nuisance = response[:, 4:]*np.array([(p+1)/sqrt(p) for p in Q[3:]])
    floor = 1e-8*(1+both(np.abs(k*coef[:, 0]).sum(axis=1)))
    B = np.column_stack((.5e-6*(h@gradient), nuisance, np.diag(floor)))
    return response[:, 1:4], d, response[:, 4], -response[:, 0], B


def solve(a, y, w, noise):
    design = w@a
    op, _, rank, sv = np.linalg.lstsq(design, w, rcond=None)
    require(rank == a.shape[1], "Rank loss")
    v = op@y
    residual = np.linalg.norm(op@a-np.eye(rank), ord=np.inf)
    require(residual < 1e-6 and np.isfinite(v).all(), "Unstable solve")
    image = op[:3]@noise
    return dict(raw=v[:3].tolist(), extra=float(v[3]) if rank == 4 else None,
                rank=int(rank), condition=float(sv[0]/sv[-1]), left_error=float(residual),
                ball=np.linalg.norm(image, axis=1).tolist(), box=np.abs(image).sum(axis=1).tolist())


def predict(job):
    packet, fit = job
    x, receipt = loan([q/10**6 for q in packet])
    a, d, col, y, b = matrices(x, fit["r"], fit["raw"])
    joint = np.column_stack((a, d))
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    require(s[-1] > 0, "Degenerate uncertainty")
    whitener = u.T/s[:, None]
    diagonal = np.diag(1/np.linalg.norm(b, axis=1))
    ident = np.eye(len(y))
    results = dict(original=solve(a, y, ident, b), radius=solve(joint, y, ident, b),
                   four=solve(np.column_stack((a, col)), y, ident, b),
                   diagonal=solve(joint, y, diagonal, b), fixed=solve(a, y, whitener, b),
                   shared=solve(joint, y, whitener, b))
    change = max(abs(t-z) for t, z in zip(results["original"]["raw"], fit["raw"], strict=True))
    require(change < 1e-7, "Reconstructed baseline differs")
    results["original"]["raw"] = fit["raw"]
    return dict(receipt=receipt, r=fit["r"], baseline_gap=change, values=results)


def forecast(args):
    src = pins(*SOURCE)
    public = check("public.json")
    require(tuple(public["primes"]) == P, "Input labels")
    old_rows = check("predictions.json")["rows"]["moving"]
    jobs = list(zip(public["packets"], [x["fit"]["wide"] for x in old_rows], strict=True))
    rows = blind_map(predict, jobs, args)
    finish("shared.json", src, args.write, rows=rows)


def evaluate(rows, forms, side):
    targets = [dict(index=f["index"], values=[dec(f[side][p-1]) for p in TARGETS]) for f in forms]
    summary = {}
    for method in METHODS:
        bank = [row["values"][method] for row in rows]
        truth = [f["second_r" if side == "second" else "r"] for f in forms]
        fields = old.fields(targets, [t["raw"] for t in bank], ("x41", "x43", "x47"))
        errors = [dec(row["raw"][2])-t["values"][2] for row, t in zip(bank, targets, strict=True)]
        stats = describe(errors)
        before = [abs(dec(row["values"]["original"]["raw"][2])-t["values"][2])
                  for row, t in zip(rows, targets, strict=True)]
        shifts = [row["extra"] if method in ("radius", "diagonal", "shared") else 0. for row in bank]
        gaps = [abs(dec(x["r"])+dec(z)-dec(r)) for x, z, r in zip(rows, shifts, truth, strict=True)]
        out = dict(fields=fields, loss47=stats, wins=sum(abs(e)<u for e, u in zip(errors, before)),
                   losses=sum(abs(e)>u for e, u in zip(errors, before)),
                   maximum_r_error=float(max(gaps)), maximum_shift=max(map(abs, shifts)),
                   maximum_condition=max(t["condition"] for t in bank),
                   failed_tight=sorted(t["index"] for t, e in zip(targets, errors) if abs(e)>dec(.003)))
        if method == "shared":
            for budget in ("box", "ball"):
                out[budget] = [dict(maximum_ratio=max(float(abs(dec(t["raw"][i])-u["values"][i])
                                                       /dec(t[budget][i])) for t, u in zip(bank, targets)),
                                    exceptions=sorted(u["index"] for t, u in zip(bank, targets)
                                                      if abs(dec(t["raw"][i])-u["values"][i])>dec(t[budget][i])))
                               for i in range(3)]
        summary[method] = out
    primary = summary["shared"]
    ok = dict(mse=all(primary["loss47"]["mse"] < v["loss47"]["mse"]
                      for k,v in summary.items() if k != "shared"),
              median=primary["loss47"]["median"] < summary["original"]["loss47"]["median"],
              tight=len(primary["failed_tight"]) < 3, raw=primary["fields"]["joint"] == len(forms))
    print(side, [(k, v["loss47"]["mse"], v["failed_tight"]) for k,v in summary.items()], ok)
    return dict(methods=summary, tests=ok)


def score(write):
    src = pins(*SOURCE, "shared.json", "catalogue.json", "exchange188.py", "loss188.py",
               "../hidden_47/score.py", "../node_guard/score_guard.py", "grade188.py")
    forms = align(check("catalogue.json")["forms"], check("public.json")["packets"])
    rows = check("shared.json")["rows"]
    require(len(rows) == len(forms), "Coverage")
    for t in rows:
        require(t["receipt"]["before"] == t["receipt"]["after"] and t["receipt"]["changed"] > 0, "Restoration")
        require(set(t["values"]) == set(METHODS), "Missing control")
    results = {k: evaluate(rows, forms, k) for k in ("first", "second")}
    finish("shared_score.json", src, write, **results,
           passed=all(all(v["tests"].values()) for v in results.values()),
           scope="Known panel, no additional prime readings. Linearized error budgets are hypothetical.")


if __name__ == "__main__":
    args = options(__doc__, ("predict", "score"))
    if args.stage == "predict":
        forecast(args)
    else:
        score(args.write)
