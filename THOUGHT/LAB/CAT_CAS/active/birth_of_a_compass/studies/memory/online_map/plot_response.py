"""Plot map weight relative to the hidden switches using the recorded decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_response.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from shrinkage import UNIT

HERE = Path(__file__).resolve().parent
FIG = HERE / "switch_response.png"


def responses():
    data = json.loads((HERE / "results.json").read_bytes())
    trace = (HERE / "decisions.jsonl").read_bytes()
    if sha256(trace).hexdigest() != data["trace"]:
        raise ValueError("Unmatched trace")
    log = {(row["s"], row["i"]): row["outcomes"] for row in map(json.loads, trace.splitlines())}
    histories = {"coherent": [], "shuffled": []}
    for stream in data["streams"]:
        first, second = stream["switches"]
        for i, end, a, b in ((first, second, "reverse", "forward"),
                             (second, 96, "forward", "reverse")):
            if end-i < 20:
                raise ValueError("Overlapping post-change windows")
            for key, arm in (("coherent", a), ("shuffled", b)):
                histories[key].append([100*log[stream["s"], i+t][arm][2]/UNIT for t in range(-3, 20)])
    return histories


def render():
    ink, gray = "#172D43", "#526477"
    fig = Figure(figsize=(10, 5.55), dpi=150, facecolor="white")
    fig.text(.083, .913, "How quickly does the Compass change its mind?",
             fontsize=19, weight="bold", color=ink)
    fig.text(.084, .853, "Weight given to the map of exceptions, chosen before each reading",
             fontsize=12, color=gray)
    ax = fig.add_axes([.086, .219, .711, .553])
    ax.set_xlim(-2.4, 20.32)
    ax.set_ylim(-1, 102)
    ax.axvspan(-2.4, .5, color="#F0F3F6")
    ax.axvline(.5, color=ink, lw=1.15, ls=(0, (3, 3)))
    ax.text(.5, 105, "Hidden change", ha="center", va="bottom", color=ink, fontsize=10)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks([-1, 1, 4, 8, 12, 16, 20], ["Before", "1", "4", "8", "12", "16", "20"])
    ax.tick_params(axis="both", labelsize=10, colors=gray, length=0, pad=8)
    ax.set_xlabel("Forecast number after the change", color=ink, fontsize=11, labelpad=8)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DDE4EA", lw=.75)
    x = np.arange(-2, 21)
    histories = responses()
    for key, label, color in [("coherent", "Rule returns", "#00796F"),
                              ("shuffled", "Sites shuffled", "#BB4521")]:
        values = np.asarray(histories[key])
        lower, upper = np.percentile(values, [25, 75], axis=0)
        avg = values.mean(axis=0)
        ax.fill_between(x, lower, upper, color=color, alpha=.12, lw=0)
        ax.plot(x, avg, color=color, lw=2.6, marker="o", ms=4.6, mec="white", mew=.7)
        ax.text(20.65, avg[-1], label, color=color, weight="bold", fontsize=11, va="center")
    fig.text(.084, .047, "Each line averages 64 switches. Shading shows the middle 50% of weights at each step.",
             color=gray, fontsize=10)
    out = BytesIO()
    fig.savefig(out, format="png", metadata={"Software": "CAT_CAS"})
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    drawing = render()
    if parser.parse_args().write:
        with FIG.open("xb") as f:
            f.write(drawing)
    if FIG.read_bytes() != drawing:
        raise ValueError("Figure differs. Check renderer and fonts.")
    print("Verified", FIG.name)
