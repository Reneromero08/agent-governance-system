"""Record the unchanged blind global and anchor searches and inspect rank before choosing sites.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B anchor200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np

from band200 import P, WIDTH, finish, options, pins, require
from choose188 import blind_map, loan
from forecast200 import LINKS, STEPS, band, kernels, observations
from prime_observer import Dirichlet
import search198
import sites198
from window import grid


def anchor(packet, powers, sites):
    x, receipt = loan([v/1e6 for v in packet])
    line, _ = grid(WIDTH, 8)
    s = Dirichlet(P[:11], x).evaluate(line)
    trial = search198.locate(s, .02)
    w = search198.refine(s, trial["global_r"], search198.column(x, s))
    fit = dict(receipt=receipt, **trial, wide=w)
    job = sites198.prepare((packet, {"fit": fit}, {"fit": fit}), powers)
    raw = {str(h): (job["matrix"]@sites[h]).real.tolist() for h in STEPS}
    ranks, ratios = {}, {}
    for key, z in raw.items():
        m = np.array(z)
        m = (m+m[:, ::-1]).T
        scale = np.r_[np.full(11, 5e-7/np.sqrt(3)), np.ones(3)]
        u, _, rank, sv = np.linalg.lstsq(m[:, :2], m[:, 2:]*scale, rcond=None)
        require(np.isfinite(u).all() and sv[0] > 0, "Nonfinite tangent")
        ranks[key] = int(rank)
        ratios[key] = float(sv[1]/sv[0])
    return dict(fit=fit, raw=raw, ranks=ranks, ratios=ratios)


def run(args):
    src = pins("anchor200.py", *LINKS, "eleven.json")
    packets = observations()
    line, _ = grid(WIDTH, 8)
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    sites = kernels(line)
    with band():
        rows = blind_map(lambda p: anchor(p, powers, sites), packets, args)
    bad = [j for j, t in enumerate(rows) if min(t["ranks"].values()) < 2]
    print("Deficient packets, zero-based", bad, flush=True)
    for j in bad:
        t = rows[j]
        print(j, t["fit"]["global_r"], t["fit"]["wide"], t["ranks"], t["ratios"], flush=True)
    finish("anchors.json", src, args.write, rows=rows, deficient=bad)


if __name__ == "__main__":
    run(options(__doc__))
