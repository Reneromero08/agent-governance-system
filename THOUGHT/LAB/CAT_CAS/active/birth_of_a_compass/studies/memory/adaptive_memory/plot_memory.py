"""Compare how much each policy trusts the map at the same hidden switches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_memory.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from io import BytesIO
import json

from matplotlib.figure import Figure
import numpy as np

from retention import HERE, UNIT, digest, seal

FIGURE = HERE / "memory.png"


def curves():
    receipt = json.loads((HERE / "public.json").read_bytes())
    d = json.loads((HERE / "results.json").read_bytes())
    if digest(HERE / "actions.jsonl") != receipt["actions"] or digest(HERE / "public.json") != d["public"]:
        raise ValueError("Changed decisions")
    names = [receipt["methods"].index(k) for k in ("learned", "r12")]
    log = list(map(json.loads, (HERE / "actions.jsonl").read_bytes().splitlines()))
    lines = [[], []]
    for stream in d["streams"]:
        t, u = stream["switches"]
        for k, (start, end) in enumerate(((t, u), (u, 96))):
            if end-start < 8:
                raise ValueError("Shorter than the common window")
            for direction in (0, 1):
                base = 80*(stream["s"]-1100)+start-16
                arm = k ^ direction
                lines[direction].append([[log[base+i][arm][m] for i in range(8)] for m in names])
    if any(len(panel) != 64 for panel in lines):
        raise ValueError("Unmatched switches")
    return np.mean(lines, axis=1)*100/UNIT


def draw():
    ink, gray, teal = "#132F42", "#59697D", "#00796F"
    fig = Figure(figsize=(10, 5.3), dpi=150, facecolor="white")
    fig.text(.076, .906, "The Compass loses trust faster than it regains it",
             color=ink, size=19, weight="bold")
    fig.text(.077, .837, "Average weight on the map before each new answer", color=gray, size=12)
    for i, (panel, title) in enumerate(zip(curves(), ("Rule breaks down", "Rule returns"), strict=True)):
        ax = fig.add_axes([.08+.472*i, .24, .355, .442])
        ax.set_title(title, loc="left", color=ink, size=13, weight="bold", pad=13)
        ax.spines[:].set_visible(False)
        ax.set_ylim(0, 102)
        ax.set_xlim(.8, 8.2)
        ax.set_xticks(range(1, 9))
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.tick_params(axis="both", colors=gray, length=0, pad=7, labelsize=10)
        ax.grid(axis="y", color="#DBE2E7", lw=.85)
        ax.set_axisbelow(True)
        for l, series, col, style in [("Learned retention", panel[0], teal, "-"),
                                      ("Fixed 75% retention", panel[1], gray, "--")]:
            ax.plot(range(1, 9), series, color=col, label=l, ls=style, lw=2.5,
                    marker="o", ms=5.8, mec="white", mew=.9)
            ax.text(8.36, series[-1], f"{series[-1]:.0f}%", va="center", color=col, size=11, weight="bold")
        ax.set_xlabel("Forecast after change", labelpad=8, color=ink, size=10.5)
        if i == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(1.27, 1.27), frameon=False,
                      fontsize=10.5, labelcolor=ink, handlelength=2.7, borderpad=0, borderaxespad=0)
    fig.text(.078, .044, "64 changes in each direction. The first answer can affect forecast 2 at the earliest.",
             size=10.5, color=gray)
    out = BytesIO()
    fig.savefig(out, format="png", metadata={"Software": "CAT_CAS"})
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    seal(FIGURE, draw(), parser.parse_args().write)
    print("Checked", FIGURE.name)
