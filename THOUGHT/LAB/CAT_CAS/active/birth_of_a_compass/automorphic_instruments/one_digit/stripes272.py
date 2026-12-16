"""Post-grid deduction. Explain the four weak columns by a near angular return.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from flint import arb, ctx
from arcs271 import angle, ball, enclosure
from grade254 import load
from peel227 import need, encoded, mode, save


def run():
    ctx.prec, ctx.threads = 192, 1
    grid = load("map272.json")["grid"]
    p = arb(12)/1000
    limit = p.tanh()
    weak = []
    rows = []
    base = (arb(2)/3).atan()*16
    mismatch = 3*arb.pi()-base
    need(0 < mismatch < arb(17)/1000, "Near return")
    for k in range(4, 65, 4):
        ratio = abs(ball(angle((3, 2), k)[1]/angle((2, 1), k)[1]))
        # Under sqrt(m/5) growth the largest isolated norm-13 signal
        # at sigma=7 is its angular ratio times (5/13)^3.
        ceiling = ratio*(arb(5)/13)**3
        if ceiling < limit:
            weak.append(k)
        else:
            need(ceiling > limit, "Isolated threshold unclassified")
        count = next(r["guaranteed"] for r in grid if r["order"] == k and r["sigma"] == 7)
        rows.append(dict(k=k, ceiling=enclosure(ceiling), observed_pairs=count))
    need(weak == [16, 32, 48, 64], "Column test")
    # Every norm-10 angular factor has modulus 1, hence a common row.
    need(arb(1)/64 > limit > arb(1)/(64*arb(2).sqrt()), "Row test")
    return dict(unit=10**13, mismatch=enclosure(mismatch), threshold=enclosure(limit),
                weak=weak, first_blocked_norm10_sigma=14, rows=rows)


if __name__ == "__main__":
    result = run()
    print(result["mismatch"], [r for r in result["rows"] if r["k"] in result["weak"]])
    save("stripes272.json", encoded(result), mode())
