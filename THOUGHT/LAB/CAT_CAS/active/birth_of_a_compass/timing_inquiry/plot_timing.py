"""Show the matched decisions on one stream and the error tradeoff across eight timing policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_timing.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from io import BytesIO
import json

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from timing import HOME, seal
from CAT_CAS.active.birth_of_a_compass.timing_inquiry.verify import witness


INK, GREY, TEAL, ORANGE, BLUE = "#162F46", "#506A7F", "#006B60", "#A1401A", "#255BA6"
ORDER = [("uniform", "Always random"), ("split", "Always split"),
         ("coin", "Random mix"), ("wait", "Wait for 5 matches"),
         ("switch", "Switch after 4"), ("fitted", "Fitted after 3"),
         ("fallback", "Random until 4"), ("challenge", "Always challenge")]


def plot(data):
    e = witness(data)
    fig = Figure(figsize=(12, 8.3), dpi=145, facecolor="white")

    def text(x, y, string, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, string, va="center", ha=align, size=size,
                 weight="bold" if bold else "normal", color=color)

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, fc=color, ec="none", zorder=0))

    text(.04, .945, "When to challenge a memory", 24, bold=True)
    text(.041, .889, "Stream 1710, panel 80    /    Both observers have four matches. A fifth activates the old rule.",
         13, GREY)
    for x, key, color, tint, title, outcome, foot in (
        (.04, "split", ORANGE, "#FFF1E9", "Keep splitting", "4 to 5 matches",
         "The old rule misses 8 of 16 signs on the next panel."),
        (.514, "test", TEAL, "#E5F5F0", "Challenge now", "4 to 0 matches",
         "The observer keeps the live forecast.")):
        j, y = e[key]
        rect(x, .665, .446, .174, tint)
        text(x+.016, .804, title, 15, color, True)
        text(x+.016, .757, f"Site {j} returns {y}", 12)
        text(x+.21, .757, outcome, 12, color, True)
        text(x+.016, .706, foot, 10.9)

    text(.041, .615, "Two stable replacements", 17, INK, True)
    text(.041, .570, "Each policy made 3,860 forecasts on 64 paired streams. Lower values are better in both columns.",
         11.5, GREY)
    for x, title in ((.041, "Question policy"), (.285, "False uses of memory"), (.63, "Brier error")):
        text(x, .506, title, 12, INK, True)
    for x, value in ((.63, ".085"), (.744, ".095"), (.858, ".105")):
        text(x, .059, value, 10, GREY, align="center")
    rect(.041, .476, .92, .002, "#CEDAE3")
    for n, (p, label) in enumerate(ORDER):
        y = .446-n*.049
        rows = [data["summary"][w][p] for w in ("novel", "third")]
        count = sum(row["uses"] for row in rows)
        error = sum(row["loss"] for row in rows)/(16*data["scale"]*sum(row["n"] for row in rows))
        color = dict(wait=ORANGE, switch=TEAL, fitted=TEAL, fallback=BLUE).get(p, GREY)
        if p in ("switch", "fitted", "fallback"):
            rect(.034, y-.023, .933, .046, "#F0F8F6" if color == TEAL else "#F1F6FD")
        text(.041, y, label, 11.5, color if color != GREY else INK, color != GREY)
        width = count*.00252
        rect(.285, y-.009, width, .018, color)
        text(.294+width, y, str(count), 11, color, True)
        for x in (.63, .744, .858):
            rect(x, y-.024, .001, .048, "#DAE2EA")
        point = .63+(error-.085)*11.4
        rect(.63, y-.001, point-.63, .002, color)
        text(point, y+.001, "\u25cf", 13, color, align="center")
        text(.957, y, f"{error:.5f}", 11.5, color, True, "right")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    output = BytesIO()
    plot(json.loads((HOME / "results.json").read_bytes())).savefig(
        output, format="png", metadata={"Software": "CAT_CAS"})
    seal(HOME / "timing.png", output.getvalue(), parser.parse_args().write)
