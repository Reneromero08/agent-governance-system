"""Use the Study 271 inversion enclosures without assuming the design envelope.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from flint import arb, acb
from arcs271 import times, basis, angle
from field271 import MODES, LOW, M, Q, W, TICK, up, down, ball
from spatial269 import fixed
from tight271 import chord, tighten
from grade254 import load
from peel227 import need, save, mode, encoded


def run():
    instrument = load("design272.json")["winner"]
    k, sigma = instrument["order"], instrument["sigma"]
    need(sigma == 9 and k == 40, "Design changed")
    geo = chord()
    t = times()
    sites = [t[0]] + [s["n"]*t[j+2] for j, s in enumerate(instrument["sites"])]
    rows = [[Q*int(i == j) for j in range(len(M))] for i in LOW]
    for z in sites:
        v = basis(MODES, k, sigma, z)
        rows.extend([[fixed(x.real) for x in v], [fixed(x.imag) for x in v]])

    # |W| <= R sqrt(m)/2. Sum every omitted direction with a<=96,
    # then m^(-4)<=a^(-8), at most a choices of b, and an integral.
    rest = sum(arb(a*a+b*b)**(-4) for a in range(2, 97)
               for b in range(1, a) if a*a+b*b > 36**2)
    den = abs(ball(angle((2, 1), k)[1]))
    remainder = (rest + arb(1)/(6*96**6)) * (arb(5)**9).sqrt() / (2*den)

    def certify(seed, R, caps, ends, c, rad):
        # Same chord residuals as tight271. No independent shell improvement needed.
        def span(i):
            lo, hi = [], []
            for residual, fees in ends:
                row = residual[i]
                mid = sum(x*y for x, y in zip(row, c, strict=True))
                err = sum(abs(x)*y for x, y in zip(row, rad, strict=True))
                err += fees[i]*Q + R*sum(caps)*W*Q
                lo.append((mid-err)//(W*Q**2))
                hi.append(-(-(mid+err)//(W*Q**2)))
            return min(lo), max(hi)

        def disk(i):
            a, b = span(i)
            u, v = span(i+1)
            center = abs(acb(a+b, u+v))/(2*Q)
            error = abs(acb(b-a, v-u))/(2*Q) + R*remainder
            need(center > error, "Nodal uncertainty")
            return center-error, center+error

        (a, b), *others = [disk(len(LOW)+2*j) for j in range(3)]
        d = [[down(TICK*(a/hi).log()), up(TICK*(b/lo).log())] for lo, hi in others]
        return dict(seed=seed, R=R, tail=up(TICK*R*remainder), d=d)

    out = []
    for i, (base, record) in enumerate(zip(load("field271.json")["rows"],
                                           load("tight271.json")["rows"], strict=True), 4):
        row = tighten(geo, rows, base, certify)
        need(row["seed"] == record["seed"] and record["simple"], "Wrong window")
        row.update(id=i, coefficients=[record["mode10"], record["mode13"]])
        print(i, row["d"], flush=True)
        out.append(row)
    need(len(out) == 8, "Window count")
    return dict(rows=out, unit=TICK)


if __name__ == "__main__":
    save("windows272.json", encoded(run()), mode())
