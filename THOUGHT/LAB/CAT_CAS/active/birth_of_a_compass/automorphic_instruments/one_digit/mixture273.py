"""Falsify a single-line explanation using a second spatial site.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
import json
from flint import arb, ctx
from field273 import reference, T, up, down
from peel227 import need, encoded, lock, save, mode


def run():
    ctx.prec = 288
    rows, boxes, wall = [json.loads(lock(s+"271.json"))["rows"][:2]
                         for s in ("field", "tight", "wall")]
    # IDs 4, 5 were chosen after seeing their separated norm-13 intervals.
    points, targets = [], []
    for row, box, w in zip(rows, boxes, wall, strict=True):
        need(w["inside"] and box["simple"] and w["seed"] == box["seed"] == row["seed"], "window")
        bounds = []
        for h in (7, 8):
            low, e = reference(row, True, h)
            high, f = reference(row, True, h, upper=True)
            need(low > e, "reference vanishes")
            bounds.append((low-e, high+f))
        points.append(bounds)
        targets.append([arb(x)/T for x in box["mode13"]])
    need(arb(rows[1]["seed"])-arb(rows[0]["seed"]) > arb(2)/10**7, "distinct windows")
    # P=D_(2+i), Q=D_(3+2i). Columns P,Q and rows heights 7,8.
    # On alpha*f4+beta*f5 the determinant is alpha*beta times this constant.
    ((a, A), (b, B)), ((c, C), (d, D)) = points
    det = (a*d-B*C, A*D-b*c)
    (x, X), (y, Y) = targets
    sep = (y-X, Y-x)
    products = [u*v for u in det for v in sep]
    ticks = 10**20
    response = [min(down(v*ticks) for v in products), max(up(v*ticks) for v in products)]
    print("mixed determinant / (alpha*beta)", response, "/", ticks)
    return dict(ids=[4, 5], heights=[7, 8], scale=ticks,
                intervals=[[[down(v*ticks), up(w*ticks)] for v,w in p] for p in points],
                wedge=[down(det[0]*ticks), up(det[1]*ticks)], coefficient=response)


if __name__ == "__main__":
    create = mode()
    save("mixture273.json", encoded(run()), create)
