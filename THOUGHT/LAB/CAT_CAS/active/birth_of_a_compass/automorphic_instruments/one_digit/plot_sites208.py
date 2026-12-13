"""Plot the two proven lower bounds for each of the 33 finite products ending at 107.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_sites208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from band208 import check, options, require

OUT = Path(__file__).with_name("PROBES208.png")


def points():
    cert = check("sites.json")
    data = check("gas_gap.json")
    require(cert["common"] == [[5, 6]] and data["sites"][-2:] == [[5, 50], [5, 100]], "Probe order")
    dots = []
    for r in data["rows"]:
        pair = r["budgets"]["107"]["expanded"][5:]
        coords = [sqrt(10**10*v["distance2"][0]/v["denominator2"][1]) for v in pair]
        flags = tuple(v["state"] == "excluded" for v in pair)
        require(any(flags) and flags == tuple(z >= 1 for z in coords), "Threshold drift")
        dots.append((r["index"], *coords, flags))
    require(len(dots) == 33, "Wrong panel")
    return dots


def draw():
    data = points()
    ink, quiet, paper = "#162c3e", "#425b6b", "#fcfbf6"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": quiet, "ytick.color": quiet, "font.size": 11})
    fig = plt.figure(figsize=(9.2, 7.0), dpi=144, facecolor=paper)
    ax = fig.add_axes([.106, .15, .857, .64], facecolor=paper)
    fig.text(.055, .93, "Two measurements rule out the 28-factor fit", weight="bold", size=19)
    fig.text(.056, .875, "33 states on 208\u2013210    /    Prime weights through 107    /    1 unit = relative error limit of 10\u207b\u2075",
             color=quiet, size=11)
    ax.set(xlim=(-.06, 4.77), ylim=(-.14, 5.46), xticks=range(5), yticks=range(6))
    ax.set_axisbelow(True)
    ax.grid(color="#dfe4e2", linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#e1ede7", edgecolor="none"))
    ax.axhline(1, color=ink, lw=1.2, ls=(0, (4, 3)))
    ax.axvline(1, color=ink, lw=1.2, ls=(0, (4, 3)))
    ax.text(.47, .50, "Below both cuts\n0 states", size=10, color=ink, ha="center", va="center")
    for kind, name, color, mark in (
            ((True, False), "Only 50", "#ac4912", "D"), ((False, True), "Only 100", "#3158ad", "^"),
            ((True, True), "Both", "#0d7469", "o")):
        group = [(x, y) for _, x, y, flag in data if flag == kind]
        xs, ys = zip(*group, strict=True)
        ax.scatter(xs, ys, s=90, c=color, marker=mark, edgecolors=paper, linewidth=1.1,
                   label=f"{name}   ({len(group)})",
                   zorder=4)
    ax.legend(loc="lower left", bbox_to_anchor=(-.018, 1.01), frameon=False, ncol=3,
              borderaxespad=0, columnspacing=1.7, handletextpad=.45)
    k, x, y, _ = min(data, key=lambda t: max(t[1:3]))
    ax.annotate(f"State {k} at t = 50    {x:.4f}", xy=(x, y), xytext=(1.28, .38),
                fontsize=10, ha="left", va="center", color=ink,
                arrowprops=dict(arrowstyle="-", color=quiet, shrinkB=7, lw=1.0,
                                connectionstyle="angle,angleA=180,angleB=96,rad=6"))
    ax.set_xlabel("Relative error lower bound at t = 50  (units of the limit)", labelpad=9)
    ax.set_ylabel("Relative error lower bound at t = 100", labelpad=8)
    fig.text(.055, .026, "Each point represents a full range of weights. Crossing either dashed line excludes a joint fit.",
             color=quiet, size=10)
    data = BytesIO()
    fig.savefig(data, format="png", metadata={"Software": "Compass"})
    plt.close(fig)
    return data.getvalue()


if __name__ == "__main__":
    opt = options(__doc__)
    output = draw()
    if opt.write:
        OUT.write_bytes(output)
    require(OUT.read_bytes() == output, "Different rendering")
