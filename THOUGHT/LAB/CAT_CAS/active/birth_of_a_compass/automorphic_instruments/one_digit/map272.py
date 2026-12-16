"""Retrospective grid at the frozen times. Which cost did the design optimize?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from flint import ctx, arb
from arcs271 import angle, ball, enclosure
from score272 import panel, measure, summarize, U, P
from grade254 import load
from peel227 import need, save, mode, encoded


def checks(rows, matrix, k, sigma, pair):
    data, signs, _ = measure(rows, matrix, k, sigma, pair)
    stats = summarize(data, signs)
    s = stats["paid"]
    return dict(order=k, sigma=sigma, nominal=stats["nominal"]["both"]["correct"],
                guaranteed=s["both"]["correct"], forced=s["both"]["wrong"],
                norm10=s["10"]["correct"], norm13=s["13"]["correct"])


def run():
    ctx.prec, ctx.threads = 160, 1
    instrument = load("design272.json")["winner"]
    pair = tuple(x["n"] for x in instrument["sites"])
    rows, matrix, _ = panel()
    grid = [checks(rows, matrix, k, s, pair) for k in range(4, 65, 4) for s in range(4, 15)]
    scored = load("score272.json")
    arms = scored["arms"]
    best = max(z["guaranteed"] for z in grid)
    tied = [z for z in grid if z["guaranteed"] == best]
    losses = {}
    for tag in ("primary", "old_sigma", "old_order", "old_settings"):
        arm = arms[tag]
        k, s = arm["order"], arm["sigma"]
        hits = arm["all"]["paid"]
        row = next(z for z in grid if z["order"] == k and z["sigma"] == s)
        need(row["guaranteed"] == hits["both"]["correct"], "Replay")
        den = angle((2, 1), k)[1]
        weights = [abs(ball(angle(z, k)[1]/den))*(arb(5)/m)**(arb(s)/2)
                   for z, m in [((3, 1), 10), ((3, 2), 13)]]
        threshold = (arb(P)/U).tanh()
        weak = []
        for i in range(len(rows)):
            values = [abs(matrix[i, j+1])*w for j, w in enumerate(weights)]
            signal = min(values)
            need(signal < threshold or signal > threshold, "Isolated boundary")
            if signal < threshold:
                weak.append(i)
        failed = set(hits["open_ids"]+hits["wrong_ids"])
        losses[tag] = dict(weights=[enclosure(v, U) for v in weights], weak=weak,
                           weak_but_passed=sorted(set(weak)-failed),
                           strong_but_failed=sorted(failed-set(weak)))
    ratio = abs(ball(angle((3, 2), 40)[1]/angle((2, 1), 40)[1]))
    equilibrium = 2*ratio.log()/(arb(13)/10).log()
    return dict(grid=grid, top=tied, diagnostics=losses, unit=U,
                equal_sigma=enclosure(equilibrium, U), equal_ratio=enclosure(ratio, U))


if __name__ == "__main__":
    output = run()
    print(output["top"], output["diagnostics"])
    save("map272.json", encoded(output), mode())
