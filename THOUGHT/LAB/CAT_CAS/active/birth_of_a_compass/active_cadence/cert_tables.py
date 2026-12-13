"""Bind the finite Lean tables to every searched history, including ties and the isolated hit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from cadence_source import check, read, tables
from cadence_plan import value


def lines(name, types, rows):
    body = ",\n   ".join("("+", ".join(map(str, row))+")" for row in rows)
    return "def "+name+" : List ("+" \u00d7 ".join(types)+") :=\n  ["+body+"]"


def concrete():
    ref = read("rule.json")
    phases = {}
    for h, g in enumerate(tables()[1]):
        hit = [(h >> i) & 1 for i in range(11)]
        m = sum(hit)
        p = min(2, sum(hit[i]*hit[i-1] for i in range(11)))
        one, pair, fb, _, _, _ = value(g)
        scores = (max(one[1::2]), pair.max(), max(fb[::2]), max(fb[1::2]))
        check(phases.setdefault((m, p), scores) == scores, "Suboptimal class varies")
        if h == 2:
            check(fb.tolist() == ref["example"]["feedback"] and
                  one.tolist() == ref["example"]["one"], "Example values")
            example = list(zip(range(1, 23), one, fb))
    rows = [(m, p, *z) for (m, p), z in sorted(phases.items())]
    signs = [tuple(z[k] for k in ("hits", "border", "miss", "hit")) for z in ref["singles"]]
    return "\n\n".join((lines("signs", ["Nat"]*2+["Int"]*2, signs),
                         lines("scores", ["Nat"]*6, rows), lines("starts", ["Nat"]*3, example)))
