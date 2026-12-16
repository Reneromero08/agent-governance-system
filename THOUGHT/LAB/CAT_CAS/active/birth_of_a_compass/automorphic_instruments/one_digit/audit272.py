"""Certify the arithmetic rankings using a second, interval-valued implementation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from flint import arb, arb_mat, ctx
from grade254 import load
from peel227 import mode, encoded, save, need
from spatial269 import up, down

SCALE = 10**12


def ticks(x):
    return [down(x*SCALE), up(x*SCALE)]


def clocks(j, norms):
    # Work in turns. Ratios avoid using the double-precision times.
    other = 13 if j == 10 else 10
    unit = (arb(other)/5).log()
    step = 4*arb.pi()/unit
    limit = arb(890793)/100
    n = int((limit/step).floor().unique_fmpz())
    need(n*step < limit < (n+1)*step, "Budget")
    freq = {m: (arb(m)/5).log()/unit for m in [j] + norms}
    for start in range(1, n+1, 48):
        block = range(start, min(n+1, start+48))
        lam = [1-(2*i*freq[j]).cos_pi() for i in block]
        c = arb_mat([[1-(2*i*freq[m]).cos_pi() for m in norms] for i in block])
        e = arb_mat([[1-(2*i*(freq[m]-freq[j])).cos_pi() for m in norms] for i in block])
        yield n, step, block, lam, c, e


def run():
    ctx.prec, ctx.threads = 144, 1
    spec = load("design272.json")
    p = arb(12)/1000
    tau = (2*p).tanh()
    modes = [(a*a+b*b, (arb(b)/a).atan()) for a in range(2, 24) for b in range(1, a)]
    norms = sorted({m for m, _ in modes if m > 13})
    need(len(modes) == 253 and sum(m == 65 for m, _ in modes) == 2, "Multiplicity")
    cases, blocked = {}, []
    for k in range(4, 65, 4):
        anchor = (k*modes[0][1]).sin()
        angular = [(m, (k*t).sin()/anchor) for m, t in modes]
        need(abs(angular[1][1]-(-1)**(1+k//4)) < arb("1e-30"), "Parity law")
        for s in range(4, 15):
            powers = [(m, w*(arb(5)/m)**(arb(s)/2)) for m, w in angular]
            tail = dict.fromkeys(norms, arb(0))
            for m, w in powers[3:]:
                tail[m] = tail[m]+abs(w)*(arb(m)/5).sqrt()
            rem = (arb(5)**(s-1)).sqrt()/(abs(anchor)*(s-3)*23**(s-3))
            f = sum(tail.values()) + rem
            x, y = [abs(v)*(arb(m)/5).sqrt() for m, v in powers[1:3]]
            if x+y+f >= 1:
                blocked.append([k, s])
                continue
            need(x+y+f < 1, "Nonzero test undecided")
            cases[k, s] = (x, y, powers[1][1], powers[2][1], list(tail.values()), f, rem)
    mat = arb_mat([v[4] for v in cases.values()]).transpose()
    choices = {(r["order"], r["sigma"]): r["sites"] for r in spec["ranked"]}
    found, total = {}, 0
    for j, target in enumerate([10, 13]):
        best = {key: None for key in cases}
        probes = []
        for x, y, w, v, _, f, rem in cases.values():
            if j:
                w, x, y = v, y, x
            a = 1-y
            q = 1+y + (x*x + 2*(a+x)*f + f*f)/a
            probes.append((w, a, 2*rem, 2*rem+f*f/(2*a)+tau*(q+2*x), tau*x))
        for count, step, block, lam, c, e in clocks(target, norms):
            leak, cross = c*mat, e*mat
            for col, (key, (w, a, rest, base, slope)) in enumerate(zip(cases, probes, strict=True)):
                for i, n in enumerate(block):
                    total += 1
                    beta = lam[i] - (cross[i, col]+rest)/a
                    if beta < 0:
                        continue
                    need(beta > 0, "Beta undecided")
                    h = (leak[i, col]+base-slope*lam[i])/(abs(w)*beta)
                    old = best[key]
                    if old is None or h < old[0]:
                        best[key] = h, n, lam[i], w
                    else:
                        need(h > old[0], "Unresolved minimum")
        need(spec["returns"][j] == count, "Number of multiples")
        for key, value in best.items():
            if value is None:
                continue
            h, n, lam, w = value
            if key in choices:
                record = choices[key][j]
                need(record["n"] == n and record["target"] == target and
                     abs(h-arb(str(record["sufficient"]))) < arb("1e-6") and
                     abs(p.tanh()/abs(w)-arb(str(record["necessary"]))) < arb("1e-6") and
                     abs(n*step-arb(str(record["t"]))) < arb("1e-7") and
                     record["sign"]*w > 0, "Numerical design drift")
            found.setdefault(key, {})[target] = (h, n, lam, w, step)
    complete = {key: max(z[0] for z in row.values()) for key, row in found.items() if len(row)==2}
    need(set(complete) == set(choices) and len(complete) == spec["feasible"], "Lost design")
    ordered = list(choices)
    for first, second in zip(ordered, ordered[1:]):
        need(complete[first] < complete[second], "Ranking")
    key = ordered[0]
    need(spec["winner"] == spec["ranked"][0] and complete[key] < arb(486)/1000, "Prediction")
    rows = []
    for target, (h, n, lam, w, step) in found[key].items():
        cutoff = p.tanh()/abs(w)
        need(cutoff < (arb(target)/5).sqrt(), "Obstruction outside class")
        rows.append(dict(target=target, n=n, phase_factor=ticks(lam), time=ticks(n*step),
                         weight=ticks(w), sufficient=ticks(h), isolated_floor=ticks(cutoff)))
    return dict(unit=SCALE, counts=dict(blocked=len(blocked), tested=total,
                complete=len(ordered), norms=len(norms)), blocked=blocked, winner=list(key),
                sites=rows, runner=ticks(complete[ordered[1]]), design_limit=ticks(complete[key]),
                prior_limit=ticks(complete[8, 7]), noise_floor=ticks(p.tanh()))


if __name__ == "__main__":
    output = run()
    print(output["counts"], output["sites"])
    save("audit272.json", encoded(output), mode())
