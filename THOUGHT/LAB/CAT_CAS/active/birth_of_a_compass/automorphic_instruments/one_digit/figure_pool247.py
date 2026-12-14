"""Show a reversal found by joining two raw records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_pool247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, QUIET, PAPER
from figure242 import rect
from figure247 import CLOUD
from peel227 import mode, save, need


def render():
    d = load("pool247.json")
    e = d["example"]
    small, large = 2050, 15871
    need([small, large] in e["observations"]["172"] and small & large == small
         and e["after"] == 9 and e["before"] == [0, 0], "Invalid witness")
    hits = sum(v["found_by_pool"] for v in d["families"].values())
    total = sum(v["actually_reversing"] for v in d["families"].values())
    need(hits == total == 66, "Check panel counts")
    p = Page("247    /    CROSS-CHECKING TWO READERS",
             "Together they saw what each reader missed",
             "Each reader asked different questions of the same simulated instrument. The contradiction appeared in their combined record.", 1)
    p.text(68, 259, "One quartet, two experiments", 23, INK, True)
    p.text(68, 298, "Calibration row 172 on levels 1, 19, 25 and 42", 17, QUIET)
    for j in range(14):
        x = 179+j*34
        p.text(x, 358, str(j+1), 15, QUIET, True, .5)
    for i, (label, mask, answer) in enumerate((("246", small, "Clears"), ("247", large, "Warning"))):
        y = 405+72*i
        col = RED if i else TEAL
        p.text(68, y+6, "Study "+label, 16, INK, True)
        for j in range(14):
            x = 179+j*34
            c = TEAL if small >> j & 1 else BLUE if mask >> j & 1 else CLOUD
            rect(p, x-13, y-15, 26, 30, c)
            if mask >> j & 1:
                p.dot(x, y, 3.4, PAPER)
        p.text(659, y+6, answer, 18, col, True)
    for x, name, col in ((68, "Original pair", TEAL), (271, "Added buttons", BLUE), (495, "Not pressed", CLOUD)):
        rect(p, x, 535, 17, 17, col)
        p.text(x+28, 550, name, 16, QUIET)
    p.text(68, 625, "Buttons 2 and 12 together cleared the warning.", 18, INK, True)
    p.text(68, 661, "Adding eleven buttons brought it back. A rule that says", 17, QUIET)
    p.text(68, 689, "more can only help fails on these two observations alone.", 17, QUIET)
    p.line(795, 241, 795, 703)
    p.text(837, 259, "Reversals exposed", 23, INK, True)
    p.text(837, 298, "Nine affected cases in this panel", 17, QUIET)
    for i, (label, amount, cost) in enumerate((("Study 246", 0, e["old"]), ("Study 247", 0, e["new"]),
                                              ("Shared record", e["after"], e["distinct"]))):
        y = 363+i*113
        p.text(837, y, label, 18, INK, True)
        p.text(1365, y, f"{amount} / 9", 22, TEAL if amount else QUIET, True, 1)
        for j in range(9):
            rect(p, 838+59*j, y+16, 52, 17, TEAL if j < amount else CLOUD)
        p.text(837, y+62, f"{cost:,} distinct paid replies", 15, QUIET)
    p.text(67, 794, "Pooling flagged all 66 reversing wirings in the wider test.", 23, INK, True)
    p.text(67, 839, "It exposed 990 of 1,067 affected row and wiring combinations. Both records must refer to the same controls and contexts.", 18, QUIET)
    return p.png()


if __name__ == "__main__":
    write = mode()
    save("POOL247.png", render(), write)
