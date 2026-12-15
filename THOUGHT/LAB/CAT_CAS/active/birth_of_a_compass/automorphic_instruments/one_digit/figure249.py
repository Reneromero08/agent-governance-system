"""Show the boundary tests and an exact alias in the dictionary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure249.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, PAPER, LINE, QUIET
from figure242 import rect
from peel227 import save, mode, need


def render():
    data = load("swarm249.json")
    ex = data["novel"]["example"]
    first, last = ex["hidden"][1:]
    need(first == ex["decoded"][2][1] and (first ^ last).bit_count() == 1, "Example")
    p = Page("249    /    COMPASS SWARMS",
             "Six questions reveal whether a hidden switch fires",
             "The Compass learned where to ask from 62 calibration rows. Six checks per spare pattern suffice in the worst case.", 1)
    p.text(68, 256, "Seven ways a row can respond", 24, INK, True)
    p.text(68, 292, "Active settings in learned order. A dark cell clears a warning.", 17)
    p.text(68, 350, "Rows", 16, QUIET, True)
    for j, text in enumerate(("None", "A", "B", "AB", "C", "AC", "BC", "ABC")):
        p.text(182+68*j, 350, text, 16, INK, True, .5)
    marks = {(t, a): ("+" if t > a else "-") for a, t, _, _ in data["blocks"]}
    for t in range(1, 8):
        y = 381+(t-1)*38
        p.text(103, y+6, str(len(data["cuts"][str(t)])), 18, INK, True, 1)
        for j in range(8):
            x = 182+68*j
            mark = marks.get((t, j))
            col = (TEAL if mark == "+" else RED) if mark else (INK if j >= t else "E0E7E6")
            rect(p, x-32, y-17, 64, 34, col)
            if mark:
                p.text(x, y+8, mark, 24, PAPER, True, .5)
    for x, token, col, label in ((68, "+", TEAL, "Test for a gain"), (352, "-", RED, "Test for a loss")):
        rect(p, x, 651, 32, 26, col)
        p.text(x+16, 671, token, 20, PAPER, True, .5)
        p.text(x+44, 671, label, 18, INK, True)
    p.text(68, 714, "One check on each side of A, B and C catches any shift.", 17)
    p.line(733, 243, 733, 716)
    p.text(777, 256, "The second trigger that looked invisible", 23, INK, True)
    p.text(777, 292, "Each square is a spare button. The two patterns differ by one.", 17)
    p.text(777, 349, "Pattern", 16, QUIET, True)
    for j in range(11):
        p.text(890+j*45, 349, str(j+1), 15, QUIET, True, .5)
    for i, h in enumerate((first, last)):
        y = 388+54*i
        p.text(777, y+6, str(h), 20, INK, True)
        for j in range(11):
            bit = h >> j & 1
            x = 890+j*45
            different = (first ^ last) >> j & 1
            rect(p, x-19, y-19, 38, 38, (TEAL if different else BLUE) if bit else "E0E7E6")
            if bit:
                p.dot(x, y, 4.2, PAPER)
    p.text(777, 504, f"The shortcut named only {first}. The full audit found both.", 17, INK)
    p.line(777, 532, 1372, 532)
    counts = data["novel"]["counts"]
    p.text(777, 574, "Unfamiliar two-pattern faults", 19, INK, True)
    p.text(1370, 574, f'{counts["recovered"]:,}', 22, INK, True, 1)
    for y, label, n, col in ((615, "Shortcut flagged an unknown rule", counts["dictionary_rejected"], BLUE),
                             (655, "Shortcut gave a wrong name", counts["dictionary_alias"], RED),
                             (707, "Full scan recovered the rule", counts["recovered"], TEAL)):
        p.text(777, y, label, 18, col, True)
        p.text(1370, y, f"{n:,}", 20, col, True, 1)
    p.text(68, 792, "A full diagnosis takes at most 12,282 replies. One stable switch must act across all calibration rows.", 19, INK, True)
    p.text(68, 837, "Simulated controls on the same 76 Picard levels. Documenting every row with a reversal can take three more replies.", 17)
    return p.png()


if __name__ == "__main__":
    save("SWARM249.png", render(), mode())
