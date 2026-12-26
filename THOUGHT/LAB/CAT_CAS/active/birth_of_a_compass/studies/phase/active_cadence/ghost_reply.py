"""Keep the warm readings and replace only the reply used to choose the last wait.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from collections import Counter
from fractions import Fraction

from cadence_source import HOME, SCALE, check, read, seal, source_hashes, tables
from cadence_plan import payoff, records, value
from payoff_audit import priced

LOCK = {
    "deadlines.json": "3cb6c4ed2c59a06bc56d1c7bf543b5ea5ff3f2e3f042d9fe515bdae6903b5680",
    "rule.json": "73df2777216413e56048cadb228804ebda58e0015dca948259ce3dfbb72f1da9",
}


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Control inputs")
    n, g = tables()
    weights, totals, strict = Counter(), Counter(), Counter()
    witness = {}
    for h, record in enumerate(records()):
        d, u, v, _ = record["choices"]["feedback"]
        x = (20+d) % 22
        _, pair, fb, _, _, _ = value(g[h])
        count = 67*n[h, 22]
        hit = 2*n[h, 22]+28*n[h, x]
        weights[d, u] += count-hit
        weights[d, v] += hit
        # A separate draw from the conditional predictive law routes
        # the second wait. Both real replies still inform the purchase.
        sham = Fraction((count-hit)*pair[d-1, u-1]+hit*pair[d-1, v-1], count)
        # Cross the two possible independent routing replies with both
        # real observations. Reprice directly by absolute position.
        cross = 0
        for mass, delay in ((count-hit, u), (hit, v)):
            y = (x+delay) % 22
            for a in (0, 1):
                for b in (0, 1):
                    cross += mass*max(0, priced(g[h], x, a, y, b))
        check(sham*count == cross, "Ghost routing")
        route_plan = pair[d-1].max()
        check(fb[d-1] >= pair.max() >= route_plan >= sham, "Timing order")
        for tag, z in (("ghost", sham), ("best_same_start", route_plan),
                       ("planned", pair.max()), ("feedback", fb[d-1])):
            totals[tag] += z
            if h == 2:
                witness[tag] = str(Fraction(196*z, 8978*67*count))
            if z < fb[d-1]:
                strict[tag] += n[h, 22]
    reference = read("deadlines.json")["yoke"]["feedback"]
    check([[weights[i, j] for j in range(1, 23)] for i in range(1, 23)] ==
          reference["weights"], "Wait law")
    exact = {tag: payoff(z, 2) for tag, z in totals.items()}
    check(str(exact["feedback"]) == reference["same_case"], "Actual return")
    results = dict(hashes=source_hashes(HOME, [*LOCK, "ghost_reply.py"]),
                   strict_mass=dict(strict), prefix_denominator=SCALE, history_2=witness,
                   exact={k: str(v) for k, v in exact.items()}, gain={k: float(v) for k, v in exact.items()})
    seal("ghost.json", results, write)
    print("Same warm history", results["gain"])
    return results
