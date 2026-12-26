"""Draw the measured disagreement table and show both outcomes on equal budgets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_challenge.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from io import BytesIO
import json

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

from acquire import HERE, RAW, apply_rule, require, seal
from questions import ACTIONS, PAID

INK, GRAY = "#152D44", "#48627A"
TEAL, RUST = "#006B61", "#A1401A"
MINT, SAND, PALE = "#D2F0E9", "#FFE9D9", "#EEF3F7"


def chart():
    t = 3*96+91
    row = json.loads(RAW.read_bytes().splitlines()[t])
    x, q = row["public"], row["q"]
    entry = json.loads(ACTIONS.read_bytes().splitlines()[3*80+91-16])[4]
    h, j = entry[1], entry[9]
    paid = list(map(json.loads, PAID.read_bytes().splitlines()[t-5:t]))
    rivals = [r for r in range(96) if all(
        (apply_rule(r, v) >> p[4][0] & 1) == p[4][1] for v, _, p in paid)]
    require((row["s"], h, q, j, rivals) == (1503, 2, 3, 8, [0, 9, 85]), "Trace drift")
    data = json.loads((HERE / "results.json").read_bytes())
    fig = Figure(figsize=(11.8, 7.4), dpi=150, facecolor="white")

    def text(x0, y, label, size=11, color=INK, bold=False, align="left"):
        fig.text(x0, y, label, size=size, color=color, weight="bold" if bold else "normal",
                 ha=align, va="center")

    def rect(x0, y, w, height, color):
        fig.add_artist(Rectangle((x0, y), w, height, fc=color, ec="none", zorder=0))

    text(.042, .934, "A fifth match or a decisive contradiction?", 23, bold=True)
    text(.043, .877, "Stream 1503, panel 91    /    Four matches so far. One more activates the stored rule.", 13, GRAY)
    text(.043, .799, "Site", 11, GRAY, True)
    labels = ["Stored rule 2", "True rule 0", "Rival 9", "Rival 85"]
    for r, label in enumerate(labels):
        text(.043, .747-.059*r, label, 12, INK if r < 2 else GRAY, r < 2)
    for site in range(16):
        center = .236+.0464*site
        word = apply_rule(h, x)
        mark = RUST if site == q else TEAL if site == j else GRAY
        text(center, .799, str(site), 11, mark, site in (q, j), "center")
        for r, rule in enumerate([h]+rivals):
            bit = apply_rule(rule, x) >> site & 1
            disagree = bit != (word >> site & 1)
            color = MINT if disagree else PALE
            if site in (q, j) and r < 2:
                color = RUST if site == q else TEAL
            rect(center-.0211, .723-.059*r, .0422, .049, color)
            text(center, .747-.059*r, str(bit), 12, "white" if color in (TEAL, RUST)
                 else TEAL if disagree else GRAY, disagree or r < 2, "center")
        if site in (q, j):
            fig.add_artist(FancyBboxPatch((center-.0215, .544), .043, .229,
                boxstyle="round,pad=0.002,rounding_size=0.004", ec=mark, fc="none", lw=1.6))
    text(.043, .484, "Site 3   /   Uniform purchase", 12, RUST, True)
    text(.043, .442, "A 1 agrees with memory. The count reaches five.", 11, GRAY)
    text(.511, .484, "Site 8   /   Proposed challenge", 12, TEAL, True)
    text(.511, .442, "All three rivals predict 1 against 0. The count would reset.", 11, GRAY)
    rect(.043, .39, .911, .002, "#CBD9E2")
    text(.043, .331, "False uses of memory", 15, INK, True)
    text(.511, .331, "Forecast error", 15, INK, True)
    text(.043, .282, "Out of 1,930 forecasts per condition", 11, GRAY)
    text(.511, .282, "Brier score across all 16 sites, lower is better", 11, GRAY)
    for r, (key, label) in enumerate(zip(("novel", "third", "shuffle"),
                                         ("New shift", "New face", "Shuffle"), strict=True)):
        g = data["summary"][key]
        y = .213-r*.053
        text(.043, y, label, 11, INK, True)
        for p, shift, color in (("uniform", .01, GRAY), ("challenge", -.01, TEAL)):
            length = .0027*g[p]["uses"]
            rect(.158, y+shift-.007, length, .014, color)
            text(.165+length, y+shift, str(g[p]["uses"]), 9, color, True)
        u, c = (g[p]["brier"] for p in ("uniform", "challenge"))
        text(.512, y, f"{u:.5f}", 12, GRAY)
        text(.634, y, f"{c:.5f}", 12, TEAL, True)
        text(.764, y, f"{c-u:+.5f}", 11, RUST if c > u else TEAL, True)
    for x0, label, color in ((.512, "Uniform", GRAY), (.634, "Challenge", TEAL), (.764, "Change", GRAY)):
        text(x0, .05, label, 10, color, True)
    for x0, label, color in ((.043, "Uniform", GRAY), (.163, "Challenge", TEAL)):
        rect(x0, .044, .016, .012, color)
        text(x0+.023, .05, label, 10, color, True)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    output = BytesIO()
    chart().savefig(output, format="png", metadata={"Software": "CAT_CAS"})
    seal(HERE / "challenge.png", output.getvalue(), parser.parse_args().write)
