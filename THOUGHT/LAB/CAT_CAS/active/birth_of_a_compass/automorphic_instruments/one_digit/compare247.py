"""Compare the two OpenCode responses on the original six calibration panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compare247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from alternate247 import discover
from audit247 import verify
from bound235 import pins
from grade247 import loaded
from learn247 import LEARN, WORLDS, sample, simulate
from peel227 import mode, save, encoded


def compare():
    original = loaded()
    truth, layout, _, _ = sample()
    comparisons = {}
    totals = {k: [0, 0] for k in ("questions", "presses")}
    for w in WORLDS:
        record = simulate(w, truth, layout, discover)
        results = verify(w, truth, layout, record)
        print(w, record["questions"], record["presses"], results, flush=True)
        comparisons[w] = dict(calibration=record, verify=results)
        for k in totals:
            totals[k][0] += original["worlds"][w][k]
            totals[k][1] += record[k]
    print(totals)
    return dict(inputs=pins(LEARN, "compare247.py", "audit247.py", "grade247.py", "alternate247.py"),
                totals=totals, panels=comparisons)


if __name__ == "__main__":
    write = mode()
    save("compare247.json", encoded(compare()), write)
