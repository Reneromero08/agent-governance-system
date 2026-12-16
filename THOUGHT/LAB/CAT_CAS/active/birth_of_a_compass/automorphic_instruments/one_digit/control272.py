"""Exploratory full-wave audit of the predeclared real-part control.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from math import isqrt
from flint import arb, acb
from arcs271 import times, basis, angle
from field271 import MODES, LOW, M, Q, W, TICK, up, down, ball
from spatial269 import fixed
from energy271 import BANDS, energy_bound
from tight271 import chord, tighten
from grade254 import load
from peel227 import need, save, mode, encoded
from score272 import summarize


def run():
    instrument = load("design272.json")["winner"]
    k = instrument["order"]
    need(k == 40, "Design change")
    geo = chord()
    t = times()
    sites = [t[0]] + [s["n"]*t[j+2] for j, s in enumerate(instrument["sites"])]
    rows = [[Q*int(i == j) for j in range(len(M))] for i in LOW]
    for z in sites:
        v = basis(MODES, k, 7, z)
        rows.extend([[fixed(x.real) for x in v], [fixed(x.imag) for x in v]])

    # energy_bound is normalized to order 8. The shell energy bound
    # on the underlying Fourier coefficients is independent of k.
    ratio = abs(ball(angle((2, 1), 8)[1]/angle((2, 1), k)[1]))
    need(sorted(LOW+sum(BANDS, [])) == list(range(len(M))) and Q % 25 == 0, "Cover")

    def certify(seed, R, caps, ends, c, rad):
        remainder = energy_bound(seed, True)*ratio*R
        budget = 14*R*Q//25

        def span(i):
            lo, hi = [], []
            for residual, fees in ends:
                r = residual[i]
                mid = sum(r[j]*c[j] for j in LOW)
                err = sum(abs(r[j])*rad[j] for j in LOW) + fees[i]*Q + R*sum(caps)*W*Q
                for band in BANDS:
                    q = sum(M[j]*r[j]**2 for j in band)
                    u = isqrt(q)
                    err += min(sum(abs(r[j])*rad[j] for j in band), (u+int(u*u < q))*budget)
                lo.append((mid-err)//(W*Q**2))
                hi.append(-(-(mid+err)//(W*Q**2)))
            return min(lo), max(hi)

        def disk(i):
            a, b = span(i)
            u, v = span(i+1)
            center = abs(acb(a+b, u+v))/(2*Q)
            error = abs(acb(b-a, v-u))/(2*Q) + remainder
            need(center > error, "Nodal uncertainty")
            return center-error, center+error

        (a, b), *others = [disk(len(LOW)+2*j) for j in range(3)]
        d = [[down(TICK*(a/hi).log()), up(TICK*(b/lo).log())] for lo, hi in others]
        return dict(seed=seed, R=R, tail=up(TICK*remainder), d=d)

    out = []
    for i, (base, record) in enumerate(zip(load("field271.json")["rows"],
                                           load("tight271.json")["rows"], strict=True), 4):
        row = tighten(geo, rows, base, certify)
        need(row["seed"] == record["seed"] and record["simple"], "Wrong window")
        row.update(id=i, coefficients=[record["mode10"], record["mode13"]])
        print(i, row["d"], flush=True)
        out.append(row)
    need(len(out) == 8, "Population")
    return dict(rows=out, unit=TICK, scores=summarize(out, [s["sign"] for s in instrument["sites"]]))


if __name__ == "__main__":
    result = run()
    print(result["scores"])
    save("control272.json", encoded(result), mode())
