"""Show the cost of evidence and the observer code chosen before grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from collections import Counter

from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, QUIET, RED, PAPER, LINE
from figure242 import rect
from peel227 import need, mode, save

CLOUD = "E5EBE8"


def repair():
    audit = load("complement248.json")
    fix = load("repair248.json")
    cases = fix["cases"]
    missing = Counter(i for case in cases for i in case["missed"])
    old = sum(c["prior_hits"] for c in cases)
    hits = sum(c["required"] for c in cases)
    need(all(c["both"]["compatible"] == 1 for c in cases), "Incomplete identification")
    need(old == audit["prior_hits"] and hits == fix["common_hits"] and
         missing == {26: 44, 52: 33} and fix["common_distinct"] == {"2": 89},
         "Repair record changed")
    p = Page("248    /    COMPLEMENTARY OBSERVERS",
             "Two questions closed every remaining gap",
             "Together the earlier readers identified all 89 wirings. They still lacked direct evidence for 77 reversals.", 1)
    p.text(68, 258, "What the logs could prove", 24, INK, True)
    p.text(68, 298, "One case pairs a warning row with a simulated wiring.", 17)
    for y, n, title in [(350, old, "Earlier logs"), (459, hits, "After both questions")]:
        p.text(68, y, title, 19, INK, True)
        p.text(714, y, f"{n:,} / {hits:,}", 22, TEAL if n == hits else INK, True, 1)
        rect(p, 68, y+18, 646, 28, "F0D6CA")
        rect(p, 68, y+18, 646*n/hits, 28, TEAL)
    p.text(68, 564, "Every miss came from just two rows", 19, INK, True)
    for y, (i, n) in zip((620, 677), sorted(missing.items())):
        p.text(68, y, f"Row {i}", 18)
        for j in range(44):
            rect(p, 166+11*j, y-17, 8, 21, BLUE if j < n else CLOUD)
        p.text(714, y, str(n), 21, BLUE, True, 1)
    p.line(762, 244, 762, 706)
    p.text(806, 258, "What the next observer paid", 24, INK, True)
    p.text(806, 298, "Worst case, in extra one-bit replies per wiring.", 17)
    for i, (cost, title, context) in enumerate((
            (audit["calls"], "Fixed questions", "Start with the Study 247 log."),
            (fix["initial_only"]["worst"], "Adaptive questions", "Use each reply to narrow the next choice."),
            (fix["both"]["worst"], "Both logs already available", "Repeat one setting on rows 26 and 52."))):
        y = 369+131*i
        color = TEAL if i == 2 else BLUE
        p.text(806, y, str(cost), 36, color, True)
        p.text(887, y-12, title, 19, INK, True)
        p.text(887, y+18, context, 16)
        rect(p, 806, y+41, 554, 8, CLOUD)
        rect(p, 806, y+41, 554*cost/36, 8, color)
    p.text(68, 792, "The two-question check was retrospective. The earlier observations still count.", 20, INK, True)
    p.text(68, 837, "Study 247 supplied 3,158 replies. Both logs together held 3,346 to 3,610 distinct replies per wiring. Same 76 archived levels.", 17)
    return p.png()


def teams():
    data = load("swarm248.json")
    ordered = data["families"]["ordered"]
    random = ordered["scramble"]["ordered"]
    addrs = [i for i in range(14) if i not in data["known_addresses"]]
    matrix = [[(block[0] >> j) & 1 for j in addrs] for block in ordered["teams"][1:-1]]
    words = list(zip(*matrix))
    need(len(words) == len(set(words)) == 11 and all(sum(c) == 3 for c in words), "Code changed")
    p = Page("248    /    COMPASS SWARMS",
             "The Compass chose the questions before any replies",
             "Eight observers tested a panel where one spare button can change a reading only while another stays off.", 1)
    p.text(68, 259, "Six groups distinguish eleven spares", 23, INK, True)
    p.text(68, 294, "Each row is a different observer. Filled squares are pressed.", 16)
    for j in range(11):
        p.text(204+47*j, 352, chr(65+j), 17, INK, True, .5)
    for i, row in enumerate(matrix):
        y = 388+42*i
        p.text(69, y+6, f"Group {i+1}", 17, INK)
        for j, bit in enumerate(row):
            x = 204+47*j
            rect(p, x-19, y-17, 38, 34, TEAL if bit else CLOUD)
            if bit:
                p.dot(x, y, 3.6, PAPER)
    p.text(68, 659, "Two more observers ask with no spares and with all eleven.", 17)
    p.text(68, 694, "Each tries the three active buttons separately.", 17)
    p.line(753, 242, 753, 709)
    p.text(798, 259, "Same cost, different evidence", 23, INK, True)
    p.text(798, 294, "24 replies and 156 button presses per row.", 17)
    for i, (name, fraction, col) in enumerate((
            ("Chosen groups", 1, TEAL),
            ("Random groups, mean", random["total_seen"]/(random["trials"]*random["gates"]), BLUE),
            ("One reader, chosen questions", 1, TEAL))):
        y = 362+i*93
        p.text(798, y, name, 18, INK, True)
        p.text(1368, y, f"{100*fraction:.1f}%", 19, col, True, 1)
        rect(p, 798, y+15, 570, 18, CLOUD)
        rect(p, 798, y+15, 570*fraction, 18, col)
    p.text(798, 634, "Coverage of 110 ordered spare pairs", 18, INK, True)
    p.text(798, 673, f"{random['perfect']} of {random['trials']} random assignments covered every pair.", 17)
    p.text(68, 792, "Each observer saw zero contradictions alone. The shared record caught every reversal in this model.", 19, INK, True)
    p.text(68, 837, "The observer library and fault rules were supplied. Simulated controls on 76 numerical Picard levels. No timing claim.", 17)
    return p.png()


if __name__ == "__main__":
    write = mode()
    save("REPAIR248.png", repair(), write)
    save("SWARM248.png", teams(), write)
