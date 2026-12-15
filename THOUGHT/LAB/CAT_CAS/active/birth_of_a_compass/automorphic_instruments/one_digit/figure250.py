"""Draw the three-reply counterexample and how the coverage cost changes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, PAPER, LINE, QUIET
from figure242 import rect
from peel227 import mode, save, need


def render():
    data = load("swarm250.json")
    cases = data["cases"]
    challenge = cases["edge"]["stress"]
    proof = challenge["examples"]["3"]["proof"]
    need(proof == [[64, 1, 5, 1], [64, 1, 3, 0], [23, 1, 3, 1]], "Illustration changed")
    p = Page("250    /    COMPASS SWARMS",
             "When should the Compass stop trusting a rule?",
             "All duplicate rows agreed in 126 stress tests. Comparing the replies across settings exposed all 126 failures.", 1)

    p.text(68, 256, "Three replies overturn one shared rule", 23, INK, True)
    p.text(68, 292, "The same button A is pressed with two different spare patterns.", 17)
    for j, label in enumerate(("Calibration row", "Pattern 3", "Pattern 5")):
        p.text((68, 365, 575)[j], 350, label, 17, QUIET, True, 0 if not j else .5)
    for j, (i, t) in enumerate(((23, 2), (64, 3))):
        y = 392+58*j
        p.text(68, y-1, f"Row {i}", 18, INK, True)
        p.text(68, y+19, f"Clears at rank {t}", 15)
        for k, h in enumerate((3, 5)):
            value = next((v for u, _, m, v in proof if (u, m) == (i, h)), None)
            color = {1: TEAL, 0: RED, None: "E5EBE9"}[value]
            label = {1: "Clear", 0: "Warning", None: "Unused"}[value]
            x = 365+210*k
            rect(p, x-101, y-21, 202, 49, color)
            p.text(x, y+10, label, 17, PAPER if value is not None else QUIET, True, .5)
    for y, tag, text, col in (
            (535, "3", "Clearing row 23 while failing row 64 requires rank 2.", BLUE),
            (590, "5", "Clearing row 64 requires rank 3 or higher.", BLUE)):
        p.dot(84, y-6, 16, col)
        p.text(84, y, tag, 16, PAPER, True, .5)
        p.text(114, y, text, 17, INK)
    p.line(68, 626, 677, 626)
    p.text(68, 668, "No one replacement can explain all three replies.", 20, TEAL, True)
    p.text(68, 706, "Remove any one reply and a shared rule fits again.", 17)
    p.line(717, 239, 717, 718)

    p.text(762, 256, "The cost of asking for a guarantee", 23, INK, True)
    p.text(762, 292, "Worst-case replies to check trust and identify a stable rule.", 17)
    full = data["floors"]["isolated"]
    for y, scope, title, detail, col in (
            (359, "rare", "Protect the most vulnerable pair", "Rows 256 and 264 only, at button A", BLUE),
            (488, "edge", "Protect every row against a persistent error", "One row differs at two neighboring spare patterns", TEAL),
            (617, "isolated", "Protect every row against an isolated error", "Even a single reply can change anywhere", RED)):
        n = cases[scope]["stable"]["worst"]["calls"]
        p.text(762, y, title, 18, INK, True)
        p.text(1370, y, f"{n:,}", 21, col, True, 1)
        rect(p, 762, y+16, 608, 19, "E1E8E6")
        rect(p, 762, y+16, 608*n/full, 19, col)
        p.text(762, y+66, detail, 16)
    p.text(68, 791, "A clean result can still hide an isolated error. The Compass can point to a specific untested reading.", 19, INK, True)
    p.text(68, 836, "Simulated controls on 76 archived Picard levels. Costs exclude 3,158 prior calibration replies. The guarantees assume one drifting row.", 17)
    return p.png()


def archive():
    from collections import Counter
    from swarm249 import reference

    early, late, _ = reference()
    m = Counter(early.values())
    data, repair = load("transfer250.json"), load("adapt250.json")
    need(data["late"]["aliases"] == [[4, 5]] and sum(late.values()) == 610, "Wrong gap")
    p = Page("250    /    ARCHIVE TRANSFER",
             "One earlier row restores a distinction lost in 610",
             "Settings 4 and 5 agree on every warning row from the last 33 levels. Seven earlier rows can tell them apart.", 1)
    p.text(68, 258, "The missing response profile", 23, INK, True)
    p.text(68, 295, "Dark cells clear the warning. Each line groups identical rows.", 17)
    for j in range(8):
        p.text(98+56*j, 350, str(j), 16, TEAL if j in (4, 5) else INK, True, .5)
    for x, tag in ((564, "Early"), (664, "Late")):
        p.text(x, 350, tag, 16, INK, True, .5)
    for t in range(1, 8):
        f = tuple(int(u >= t) for u in range(8))
        y = 386+41*(t-1)
        if t == 5:
            rect(p, 62, y-20, 645, 40, "FCE4D7")
        for j in range(8):
            x = 98+56*j
            col = (TEAL if f[j] else "C7E7DF") if j in (4, 5) else (INK if f[j] else "E3EAE9")
            rect(p, x-26, y-18, 52, 36, col)
            if j in (4, 5):
                p.text(x, y+6, str(f[j]), 16, PAPER if f[j] else TEAL, True, .5)
        p.text(564, y+7, str(m[f]), 18, TEAL if t == 5 else INK, True, .5)
        p.text(664, y+7, str(late.get(f, 0)), 18, RED if t == 5 else INK, True, .5)
    p.line(68, 660, 706, 660)
    p.text(68, 698, "Total warning rows", 17, INK, True)
    p.text(564, 698, str(len(early)), 19, INK, True, .5)
    p.text(664, 698, str(sum(late.values())), 19, INK, True, .5)
    p.line(747, 240, 747, 711)
    p.text(788, 258, "Which observations should return?", 23, INK, True)
    p.text(788, 298, "The Compass searched the 62 earlier calibration rows.", 17)
    for y, num, heading, a, b in (
            (364, "0", "Without an earlier row",
             "A switch from 4 to 5 changes no late answer.",
             "Even an exhaustive scan can look clean."),
            (494, "1", "Restore the missing distinction",
             "Row 52 separates the settings. Six others work too.",
             "The restored profile still has no second copy."),
            (625, "3", "Give every profile a second copy",
             "Rows 52 and 59 make a pair. Row 172 fills the last gap.",
             "There are 42 equally small choices.")):
        p.dot(816, y+7, 25, RED if num == "0" else TEAL)
        p.text(816, y+14, num, 20, PAPER, True, .5)
        p.text(859, y, heading, 19, INK, True)
        p.text(859, y+33, a, 16)
        p.text(859, y+61, b, 16)
    need(repair["early_ids"] == [52, 59, 172] and data["identification_and_twins"]["ways"] == 42,
         "Repair changed")
    p.text(68, 792, "The revised schedule recovered all 147 stable rules tested and detected all 30 injected errors.", 19, INK, True)
    p.text(68, 837, "Retrospective comparison of simulated interventions on the same 76 Picard levels. Early rows use the first 43 levels.", 17)
    return p.png()


if __name__ == "__main__":
    write = mode()
    save("SWARM250.png", render(), write)
    save("TRANSFER250.png", archive(), write)
