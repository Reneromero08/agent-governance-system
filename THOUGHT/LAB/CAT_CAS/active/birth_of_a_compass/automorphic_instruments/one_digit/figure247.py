"""Draw a falsifying intervention and the cost of certifying a prior.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from bound235 import load
from figure241 import Page, INK, TEAL, BLUE, RED, QUIET
from figure242 import rect
from peel227 import mode, save, need

MINT = "DDEFE8"
ROSE = "F9E4DA"
CLOUD = "E7EDEC"


def limits():
    d = load("limits247.json")
    n, q = d["unchecked"], d["further_for_95_percent"]
    case = d["witnesses"]["hidden_loss"]
    a, b = case["reversal"]
    need((a, b) == (512, 513) and case["row"] == 10, "Different twin")
    p = Page("247    /    THE COST OF A GUARANTEE",
             "One changed reply escapes every saved check",
             "Study 246 paid for 407 replies. Two instruments can agree on all of them and disagree about whether adding a button helps.", 1)
    p.text(66, 264, "A counterexample on calibration row 10", 23, INK, True)
    p.text(66, 301, "Both instruments agree on all 14 single buttons and all-on.", 17, QUIET)
    for x, val in ((68, "BUTTONS"), (381, "ORIGINAL"), (598, "ALTERED")):
        p.text(x, 366, val, 15, QUIET, True, 0 if x == 68 else .5)
    for i, name in enumerate(("10", "10 + 1", "All 14")):
        y = 418 + i*72
        p.text(68, y+6, name, 21, INK, i == 1)
        for j, x in enumerate((381, 598)):
            flipped = j == 1 and i == 1
            rect(p, x-88, y-25, 176, 50, ROSE if flipped else MINT)
            p.text(x, y+7, "Warning" if flipped else "Clear", 20, RED if flipped else TEAL, True, .5)
    p.text(68, 642, "Button 1 restores the warning only in the altered instrument.", 17, INK)
    p.text(68, 677, "The old reader inferred the middle row without asking.", 17, QUIET)
    p.line(730, 248, 730, 700)
    p.text(779, 264, "Can random checks catch it?", 23, INK, True)
    p.text(779, 301, "Worst case for one change hidden anywhere", 17, QUIET)
    p.text(779, 332, "among the {:,} unanswered questions.".format(n), 17, QUIET)
    for i, count in enumerate((1000, n//10+1, n//2, q)):
        y = 393 + 66*i
        p.text(779, y+6, "{:,}".format(count), 18, INK, True)
        rect(p, 912, y-10, 327, 20, CLOUD)
        rect(p, 912, y-10, 327*count/n, 20, TEAL if i == 3 else BLUE)
        p.text(1367, y+6, ("%.3f%%" if i == 0 else "%.0f%%") % (100*count/n), 19, INK, True, 1)
    p.text(779, 683, "Extra probes sampled uniformly without replacement", 16, QUIET)
    p.text(67, 797, "The original evidence still works under its assumptions.", 23, INK, True)
    p.text(67, 841, "An arbitrary one-reply change is a stress test. The six structured panels make a much narrower demand.", 18, QUIET)
    return p.png()


def revisions():
    d = load("grade247.json")["tags"]["nominal"]["worlds"]
    check = load("audit247.json")["worlds"]
    focus = d["priority"]["panels"]["late"]
    sample = d["priority"]["examples"]["rescued"]
    need(sample["levels"] == [43, 54, 74, 75] and focus["all_fails"] == 240, "Changed case")
    p = Page("247    /    TESTING THE OBSERVER",
             "A successful fix can fail when you add a control",
             "The Compass saw 14 anonymous buttons. On the disjoint 33 levels, a simulated control conflict defeated the all-on rule.", 1)
    p.text(67, 256, "One quartet from the later levels", 23, INK, True)
    p.text(67, 294, "Levels 43, 54, 74 and 75. The pilot overrides X.", 18, QUIET)
    p.text(68, 352, "REQUEST", 15, QUIET, True)
    p.text(344, 352, "EFFECTIVE", 15, QUIET, True, .5)
    p.text(556, 352, "RESULT", 15, QUIET, True, .5)
    for i, (index, label, actual) in enumerate(((0, "None", "None"), (1, "X", "X"),
                               (5, "X + pilot", "Pilot"), (7, "X + Y + pilot", "Y + pilot"),
                               (3, "X + Y", "X + Y"))):
        ok = sample["replies"][index]
        y = 394+54*i
        color = TEAL if ok else RED
        rect(p, 68, y-20, 582, 42, MINT if ok else ROSE)
        p.text(85, y+7, label, 19, INK, True)
        p.text(344, y+7, actual, 18, INK, False, .5)
        p.text(556, y+7, "Clears" if ok else "Warning", 18, color, True, .5)
    p.text(68, 683, "X alone works. The full request fails.", 20, INK, True)
    p.line(695, 245, 695, 702)
    p.text(737, 256, "What happened to all 610 warnings?", 23, INK, True)
    p.text(737, 294, "Same simulated priority rule in every case", 18, QUIET)
    yes = focus["warnings"] - focus["all_fails"]
    counts = (yes, focus["rescued"], focus["impossible"])
    point = 738
    for n, col in zip(counts, (BLUE, TEAL, RED), strict=True):
        w = n*625/focus["warnings"]
        rect(p, point, 341, w, 44, col)
        point += w
    for i, (n, col, title) in enumerate(zip(counts, (BLUE, TEAL, RED),
                          ("All-on succeeded", "Only a smaller request worked",
                           "No request could clear the warning"), strict=True)):
        y = 436+i*53
        p.dot(748, y-7, 7, col)
        p.text(833, y, str(n), 24, col, True, 1)
        p.text(862, y, title, 19, INK)
    p.line(738, 579, 1365, 579)
    need(check["priority"]["primary"]["best_depth"] == 2 and focus["new"]["errors"] == 0,
         "Policy failed")
    p.text(737, 631, "610 correct decisions in at most two replies each", 21, TEAL, True)
    p.text(737, 674, "584 minimum requests and 26 correct no-remedy calls.", 18, QUIET)
    p.text(67, 794, "A different fault cost a third question.", 23, INK, True)
    p.text(67, 837, "When the ranking varied across quartets, adding controls never hurt. The best single request depended on the quartet.", 18, QUIET)
    return p.png()


if __name__ == "__main__":
    write = mode()
    save("LIMITS247.png", limits(), write)
    save("REVISION247.png", revisions(), write)
