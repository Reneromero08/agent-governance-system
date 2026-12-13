"""Measure the direct response at 53 and the effect of fitting the other unknowns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B turning202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from statistics import median
import numpy as np

from band202 import check, finish, options, pins, require
from choose188 import loan
from design import both, kernel
from forecast202 import LINKS


def run(write):
    src = pins("turning202.py", *LINKS, "fixed202.py", "placement202.py", "eleven.json",
               "predictions.json", "sites53.json", "fixed53.json", "forecasts53.json")
    packets = check("eleven.json")["packets"]
    details = check("predictions.json")["details"]
    banks = [check(k+".json")["rows"] for k in ("sites53", "fixed53", "forecasts53")]
    rows = []
    for p, t, plan, one, prior in zip(packets, details, *banks, strict=True):
        _, receipt = loan([q/10**6 for q in p])
        w = t["attempts"][-1]["fit"]
        require(receipt == w["receipt"], "Wrong packet")
        r = w["wide"]["r"]
        u = np.log(2*np.pi*np.array([41., 41., 47.])/r)+np.array([.06, .065, .06])
        h = both(kernel(u, r)[0])[:, 52]
        ratio = 2*np.pi*53*np.exp(-u)/r
        require(np.allclose(ratio, 53*np.exp(-np.array([.06, .065, .06]))/[41, 41, 47],
                            rtol=1e-14, atol=0), "Inconsistent height")
        rows.append(dict(r=r, argument=ratio.tolist(), response=h.tolist(),
                         amplification=abs(float(h[2]/h[0])),
                         scales=dict(original=prior["same"]["scale"][-1], fixed=one["scale"][-1],
                                     dense=plan["dense"]["scale"][-1], shifted=prior["extra"]["scale"][-1])))
    gains = [v["amplification"] for v in rows]
    summary = dict(minimum=min(gains), median=median(gains), maximum=max(gains),
                   medians={k: median(t["scales"][k] for t in rows) for k in rows[0]["scales"]})
    print(summary)
    finish("turning.json", src, write, rows=rows, summary=summary,
           scope="Post hoc one-column response at three heights. Scales also include other directions.")


if __name__ == "__main__":
    run(options(__doc__).write)
