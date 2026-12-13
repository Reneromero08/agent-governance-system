"""Check general Lean laws and the 132 rational certificates of optimal residual correction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify_feedback208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median

from band208 import check, finish, options, pins, require
from feedback208 import SOURCES, support
from four208 import LATE, prepare
from four_box208 import TARGETS, estimate, mix, unpack
from missing208 import norm
from pairbox206 import dot
from theory194 import proof

LAWS = ("unit", "bound", "reflect", "attains", "signal", "leastLinear", "lower", "cancellation",
        "exclusion", "strictUnit", "uniqueWeight")
SRC = ("certify_feedback208.py", "theory194.py", "verify188.py", "Correction.lean", "feedback.json", *SOURCES)


def certify(cells, b, h, item):
    fit, B = estimate([unpack(b["fits"][str(i)], cells) for i in LATE])
    require(fit == b["late"], "Four-reading fit")
    row, y, e, _ = unpack(h["reading"], cells)
    g = [x-v for x, v in zip(e, mix(row, B), strict=True)]
    d = y-dot(row, [Q(fit[str(p)]["point"]) for p in TARGETS])
    require(d == Q(h["test"]["residual"]) and norm(g) == Q(h["test"]["shared"]), "Residual")
    require(g[-3], "Missing 107 response")
    proportion = abs(g[-3])/norm(g)
    out = {}
    for p, a in zip(TARGETS, B, strict=True):
        ans = item["answers"][str(p)]
        z = list(map(Q, ans["witness"]["world"]))
        w, r = Q(ans["w"]), Q(ans["radius"])
        require(len(z) == 77 and max(map(abs, z)) <= 1 and r == support(a, g, w)
                and dot(g, z) == 0 and dot(a, z) == r, "Missing minimax certificate")
        require(a[-3] == w*g[-3] and abs(z[-3]) < 1, "Uniqueness certificate")
        require(ans["same"] and Q(ans["opt"]) == Q(ans["cancel"]) == Q(fit[str(p)]["point"])-w*d,
                "Point estimates disagree")
        out[str(p)] = str(z[-3])
    return dict(index=item["index"], share=str(proportion), slack_coordinate=out)


def run(write):
    src = pins(*SRC)
    kernel = proof("Correction", LAWS)
    _, cells = prepare()
    rows = [certify(*case) for case in zip(cells, check("four.json")["rows"],
            check("fifth.json")["rows"], check("feedback.json")["rows"], strict=True)]
    shares = [float(Q(v["share"])) for v in rows]
    print(kernel["status"], "Laws", len(LAWS), "Certifications", len(rows)*4,
          "107 share", min(shares), median(shares), max(shares))
    finish("optimal.json", src, write, kernel=kernel, rows=rows, certified=len(rows)*4,
           scope="Lean verifies the implications. Exact rational replay checks their hypotheses per row. "
           "Each claim concerns one target estimate and one scalar residual under the shared box.")


if __name__ == "__main__":
    run(options(__doc__).write)
