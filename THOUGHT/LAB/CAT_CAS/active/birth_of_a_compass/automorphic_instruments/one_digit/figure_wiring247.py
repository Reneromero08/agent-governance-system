"""Show three exact objectives on the same record and the same 89 alternatives.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_wiring247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, QUIET
from figure242 import rect
from figure247 import MINT, ROSE, CLOUD
from peel227 import mode, need, save


def render():
    wiring = load("rewire247.json")
    tasks = load("tasks247.json")
    exposure = load("replay_wiring247.json")["variants"]["1->7"]["all"]
    need(wiring["surviving"] == 89 and wiring["base"] == 3158 and
         tasks["classes"] == 23 and tasks["depths"] == [2, 5, 7], "Changed decision counts")
    need(exposure["with_reversal"] == 1909 and exposure["decreased_cost"] == 120, "Changed examples")
    p = Page("247   /   THE HIDDEN BUTTON",
             "How much do you need to know to act?",
             "89 wiring rules gave the same 3,158 replies. The cost of telling them apart depends on the decision you need to make.", 1)
    p.text(66, 256, "A shortcut the Compass missed", 23, INK, True)
    p.text(67, 296, "One quartet on levels 1, 19, 25 and 42", 18, QUIET)
    p.text(67, 348, "REQUEST", 15, QUIET, True)
    p.text(373, 348, "CLEAN", 15, QUIET, True, .5)
    p.text(553, 348, "HIDDEN LINK", 15, QUIET, True, .5)
    for i, label in enumerate(("X alone", "X + spare", "X + spare + Y", "X + Y + pilot")):
        y = 395+i*56
        p.text(67, y+6, label, 19, INK, i == 1)
        for x, success in ((373, i == 3), (553, i in (1, 3))):
            rect(p, x-80, y-22, 160, 44, MINT if success else ROSE)
            p.text(x, y+6, "Clears" if success else "Warning", 18,
                   TEAL if success else RED, True, .5)
    p.text(67, 644, "The spare works with X only when Y and the pilot are off.", 17, INK)
    p.text(67, 681, "Adding Y breaks the shortcut.", 18, RED, True)
    p.line(680, 243, 680, 700)
    p.text(725, 256, "Minimum extra replies in the worst case", 23, INK, True)
    items = (("Is a cheaper fix possible?", "Two possible triggers need separate checks."),
             ("Which buttons should I press?", "22 hidden pairs or the original three-button fix."),
             ("Which wiring do I have?", "Six replies can identify at most 64 of 89 rules."))
    for i, ((title, label), n) in enumerate(zip(items, tasks["depths"], strict=True)):
        y = 333+i*136
        p.text(725, y, title, 19, INK, True)
        p.text(1366, y+35, str(n), 40, TEAL if i < 2 else BLUE, True, 1)
        for k in range(7):
            rect(p, 726+k*81, y+18, 74, 15, (TEAL if i < 2 else BLUE) if k < n else CLOUD)
        p.text(725, y+67, label, 17, QUIET)
    p.text(67, 795, "A limited guarantee for one hidden interaction", 23, INK, True)
    p.text(67, 838, "Simulated controls on 76 archived levels. One binary reply can test several buttons together. Calibration is already paid.", 18, QUIET)
    return p.png()


if __name__ == "__main__":
    write = mode()
    save("WIRING247.png", render(), write)
