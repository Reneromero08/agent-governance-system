"""Compare the sensitivity and visibility of a hidden prime at eight spacings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sites198.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
import json
from unittest.mock import patch

import numpy as np

from band198 import P, WIDTH, check, finish, options, path, pins, require
from digitbase import HERE
from choose188 import blind_map, loan
from forecast198 import LINKS
from prime_observer import Dirichlet, dirichlet_coefficients, gamma_log
from score198 import align, stats
import search198
from window import grid

SPACINGS = tuple(range(5, 41, 5))   # units of .001 in log height
OMITTED = (41, 43, 47)
SRC = ("SITES198.md", "sites198.py", "score198.py", *LINKS, "short.json", "eleven.json")


def prepare(job, powers):
    packet, plain, project = job
    x, receipt = loan([u/1e6 for u in packet])
    require(receipt == plain["fit"]["receipt"] == project["fit"]["receipt"] and len(x) == 11,
            "Wrong packet")
    line, _ = grid(WIDTH, 8)
    s = Dirichlet(P[:11], x).evaluate(line)
    b = search198.column(x, s)
    fit = project["fit"]["wide"]
    r, w = fit["r"], fit["inferred"]
    coefficients = []
    for h in 1e-6*np.eye(11):
        plus, minus = [dirichlet_coefficients(P, np.r_[x+v, w]) for v in (h, -h)]
        coefficients.append((plus-minus)/2e-6)
    full = dirichlet_coefficients(P, np.r_[x, w])
    for axis in np.eye(3):
        coefficients.append(dirichlet_coefficients((*P, *OMITTED), np.r_[x, w, axis])-full)
    d = np.array(coefficients)@powers.T

    def normalized(t):
        factors = np.exp(gamma_log(line, t)-gamma_log(2.5, t).real)
        factors[[0, -1]] *= .5
        return factors

    j = (s+w*b)*(normalized(r+1e-5)-normalized(r-1e-5))/2e-5
    response = np.vstack([j, np.vstack([b, d])*normalized(r)])
    return dict(s=s, b=b, matrix=response, receipt=receipt, start=plain["fit"]["global_r"],
                ordinary=plain["fit"]["wide"], projected=fit)


def sensitivity(response):
    z = response.real
    columns = (z+z[:, ::-1]).T
    M, E = columns[:, :2], columns[:, 2:]
    require(M.shape == (9, 2) and E.shape == (9, 14), "Derivative shape")
    scale = np.r_[np.full(11, 5e-7/np.sqrt(3)), np.ones(3)]
    values, _, rank, singular = np.linalg.lstsq(M, E*scale, rcond=None)
    require(rank == 2 and np.isfinite(values).all(), "Unidentifiable local fit")
    error = np.linalg.norm(values, axis=1)
    return dict(r=float(error[0]), w=float(error[1]), strength=float(np.linalg.norm(M[:, 1])),
                singular=singular.tolist(), rounding=np.linalg.norm(values[:, :11], axis=1).tolist(),
                other=np.linalg.norm(values[:, 11:], axis=1).tolist())


def local(job, kernel, step):
    plain = search198.refine(job["s"], job["start"])
    project = search198.refine(job["s"], job["start"], job["b"])
    if step == 20:
        require(plain == job["ordinary"] and project == job["projected"], "Anchor changed")
    return dict(step=step, plain=plain, project=project, risk=sensitivity(job["matrix"]@kernel))


def choose(records):
    require(tuple(v["step"] for v in records) == SPACINGS, "Lost spacing")
    out = {k: min(records, key=lambda v: v["risk"][k])["step"] for k in ("r", "w")}
    out["strong"] = max(records, key=lambda v: v["risk"]["strength"])["step"]
    return out


def fit(args):
    src = pins(*SRC)
    bank = check("short.json")["rows"]
    data = json.loads((HERE/path("eleven.json")).read_bytes())
    start = list(zip(data["packets"], bank["plain"], bank["project"], strict=True))
    line, old = grid(WIDTH, 8)
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    jobs = blind_map(lambda item: prepare(item, powers), start, args)
    estimates = []
    for step in SPACINGS:
        k = old if step == 20 else np.exp(-(line[:, None]-.5)*(step/1000*np.arange(-4, 5)))
        # All workers see the same fixed local kernel for this batch.
        with patch.object(search198, "grid", return_value=(line, k)):
            estimates.append(blind_map(lambda job: local(job, k, step), jobs, args))
        print("Spacing", step, flush=True)
    rows = [dict(receipt=job["receipt"], records=items, choices=choose(items))
            for job, items in zip(jobs, zip(*estimates, strict=True), strict=True)]
    finish("sites.json", src, args.write, rows=rows)


def score(write):
    src = pins(*SRC, "catalogue.json", "sites.json")
    ordered = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    sites = check("sites.json")["rows"]
    rows = []
    work = dict(plain=0, project=0)
    for f, packet in zip(ordered, sites, strict=True):
        require(choose(packet["records"]) == packet["choices"], "Decision drift")
        values = {}
        for t in packet["records"]:
            for key in work:
                work[key] += t[key]["evaluations"]
            values[str(t["step"])] = dict(plain=abs(t["plain"]["r"]-f["second_r"]),
                                           r=abs(t["project"]["r"]-f["second_r"]),
                                           w=abs(t["project"]["inferred"]-f["second"][36]),
                                           edge=[t[key]["edge"] for key in work])
        for label, step in packet["choices"].items():
            values[label] = values[str(step)]
        rows.append(dict(index=f["index"], values=values, choices=packet["choices"]))
    fixed = [str(k) for k in SPACINGS]
    summary = {}
    for k in (*fixed, "r", "w", "strong"):
        results = [u["values"][k] for u in rows]
        entry = {a: stats([t[a] for t in results], tol) for a, tol in
                 (("plain", .0001), ("r", .0001), ("w", .01))}
        entry["edges"] = [sum(v["edge"][j] for v in results) for j in (0, 1)]
        summary[k] = entry
        print(k, [f"{entry[a]['median']:.5g} / {entry[a]['passed']}" for a in ("plain","r","w")])
    counts = {k: dict(Counter(str(t["choices"][k]) for t in rows)) for k in ("r","w","strong")}
    best = {a: min(fixed, key=lambda k: summary[k][a]["median"]) for a in ("plain","r","w")}
    distinct = sum(t["choices"]["r"] != t["choices"]["w"] for t in rows)
    n = len(rows)
    tests = dict(ordinary=summary["10"]["plain"]["median"] < summary["20"]["plain"]["median"],
                 weight=summary["10"]["w"]["median"] > summary["20"]["w"]["median"],
                 wide=10*counts["strong"].get("40", 0) >= 9*n,
                 wide_miss=min(summary["40"][a]["passed"] for a in ("r","w")) < n,
                 **{a: summary[a][a]["median"] < summary["strong"][a]["median"] for a in ("r","w")})
    print(counts, best, distinct, tests)
    finish("site_scores.json", src, write, rows=rows, summary=summary, best_fixed=best,
           different=distinct, selection=counts, tests=tests, local_evaluations=work,
           scope="Retrospective on 33 cases, only the local sites change.")


if __name__ == "__main__":
    args = options(__doc__, ("fit", "score"))
    if args.stage == "fit":
        fit(args)
    else:
        score(args.write)
