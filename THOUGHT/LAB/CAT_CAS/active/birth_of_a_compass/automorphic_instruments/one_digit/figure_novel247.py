"""Draw the difference between new levels and new response patterns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_novel247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from bound235 import load
from figure241 import Page, INK, BLUE, TEAL, RED, QUIET
from figure242 import rect
from figure247 import ROSE
from peel227 import mode, save, need


def render():
    data = load("novel247.json")["worlds"]
    first, total, before, after = 0, 0, 0, 0
    p = Page("247    /    WITHHELD BEHAVIOR",
             "New levels can still give familiar answers",
             "All 610 later warnings had familiar response patterns. What happens when an entire pattern disappears from training?", 1)
    p.text(67, 259, "Remove one pattern, retrain, then test it", 23, INK, True)
    p.text(67, 295, "Each square represents one held-out pattern in a panel.", 17, QUIET)
    for x, s, col in ((68, "Correct minimum or no remedy", BLUE), (414, "Wrong decision", RED)):
        rect(p, x, 330, 17, 17, col)
        p.text(x + 28, 345, s, 16, INK)
    for i, (key, name) in enumerate((("clean","Clean"), ("swap","Swapped"), ("priority","Pilot priority"),
                                     ("interior","Override restored"), ("inhibitor","Hidden inhibitor"),
                                     ("crossover","Changing rank"))):
        d = data[key]["summary"]
        k = d["before"]["right"]
        n = d["calibration_types"]
        first += k
        total += n
        before += d["tree_queries"][0]
        after += d["verified_queries"][0]
        need(d["after"]["right"] == n and d["unrepresented"] == 0, "Revision needed")
        y = 397+i*54
        p.text(68, y+6, name, 18, INK, True)
        for j in range(n):
            rect(p, 280+34*j, y-13, 26, 26, BLUE if j < k else RED)
        p.text(700, y+6, f"{k} / {n}", 18, INK, True, 1)
    p.line(744, 245, 744, 701)
    p.text(787, 259, "What did checking cost?", 23, INK, True)
    p.text(787, 295, "One decision per pattern, pooled over six panels", 17, QUIET)
    for j, (label, score, cost, color) in enumerate((("Learned policy", first, before, BLUE),
                                                      ("Policy with direct checks", total, after, TEAL))):
        y = 380+j*162
        p.text(787, y, label, 19, INK, True)
        p.text(1365, y, f"{score} / {total}", 26, color, True, 1)
        rect(p, 788, y+20, 576, 30, ROSE)
        rect(p, 788, y+20, 576*score/total, 30, color)
        p.text(787, y+85, f"{cost} binary replies   /   {cost/total:.2f} per decision", 18, QUIET)
    p.text(787, 690, "Training replies excluded. Equal weight per held-out type.", 16, QUIET)
    p.text(67, 793, "Every fold still found all the relevant controls.", 23, INK, True)
    p.text(67, 837, "Direct checks test smaller choices and the proposed fix. Their guarantee depends on knowing all influential controls.", 18, QUIET)
    return p.png()


if __name__ == "__main__":
    write = mode()
    save("NOVEL247.png", render(), write)
