"""Visualize timing transfer and the concentration of the measured benefit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_distance.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from io import BytesIO
import json

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from paths import BASES, HOME, TEST, TRAIN, seal

INK, MUTED, FIT, RULE, BASE = "#162E43", "#486174", "#AC461D", "#007468", "#305EAD"


def plot(data, fit, diagnosis):
    fig = Figure(figsize=(11.6, 7.7), dpi=150, facecolor="white")

    def text(x, y, body, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, body, color=color, fontsize=size, weight="bold" if bold else "normal",
                 ha=align, va="center")

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, fc=color, ec="none", zorder=0))

    text(.043, .938, "When does the Compass start challenging memory?", 21, bold=True)
    text(.044, .878, "An old rule takes over after T matches. We changed T and tested three unseen settings.",
         12.5, MUTED)
    ax = fig.add_axes([.086, .425, .451, .337])
    ticks = sorted((*TRAIN, *TEST))
    optimal = fit["weighted"]["affine"]
    points = dict(zip(TRAIN+TEST, optimal["train"]+optimal["test"], strict=True))
    for x in TEST:
        ax.axvspan(x-.28, x+.28, color="#FDF1E8", lw=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5EC", lw=.9)
    ax.set_xticks(ticks)
    ax.set_yticks(range(0, 11, 2))
    ax.set_ylim(-.5, 10.5)
    ax.set_xlim(2.6, 9.4)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.plot(ticks, [t-1 for t in ticks], color=RULE, lw=2.5, ls="--")
    ax.plot(ticks, [points[t] for t in ticks], color=FIT, lw=2)
    for t in ticks:
        ax.plot(t, points[t], marker="o", ms=8.5 if t in TEST else 6, mec=FIT, mew=1.8,
                mfc=FIT if t in TEST else "white")
    ax.set_xlabel("Matches needed to activate memory (T)", color=MUTED, labelpad=7, size=11)
    text(.044, .805, "Matches before the first challenge", 13, INK, True)
    text(.585, .795, "Learned timing", 13, FIT, True)
    text(.585, .748, "Solid line. Filled dots mark the unseen settings.", 10.5, MUTED)
    text(.585, .680, "One match before activation", 13, RULE, True)
    text(.585, .633, "Dashed line. This is the rule we supplied.", 10.5, MUTED)
    for x, header in ((.609, "T"), (.726, "Learned"), (.890, "Supplied")):
        text(x, .560, header, 10.5, MUTED, True, "center")
    for n, t in enumerate(TEST):
        y = .512-.046*n
        text(.609, y, str(t), 12, INK, True, "center")
        text(.726, y, str(points[t]), 12, FIT, True, "center")
        text(.890, y, str(t-1), 12, RULE, True, "center")

    fraction = diagnosis["low_share"]
    rect(.043, .318, .91, .002, "#CDD9E1")
    text(.043, .273, f"Threshold 3 accounts for {fraction:.1%} of the gain over waiting for four matches",
         14, INK, True)
    text(.043, .227, "Reduction in weighted forecast error using the supplied rule, averaged over both fallbacks.",
         11, MUTED)
    diffs = data["paired"]["before_vs_fixed4"]["by_threshold"]
    for i, t in enumerate(TEST):
        y = .171-i*.052
        text(.043, y, f"T = {t}", 11.5, INK, True)
        val = -diffs[str(t)]
        rect(.133, y-.009, val*16.5, .018, RULE)
        text(.938, y, f"{val:.6f}", 11.5, RULE, True, "right")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    data = [json.loads((HOME / f).read_bytes()) for f in ("results.json", "fit.json", "diagnosis.json")]
    output = BytesIO()
    plot(*data).savefig(output, format="png", metadata={"Software": "CAT_CAS"})
    seal(HOME / "distance.png", output.getvalue(), parser.parse_args().write)
