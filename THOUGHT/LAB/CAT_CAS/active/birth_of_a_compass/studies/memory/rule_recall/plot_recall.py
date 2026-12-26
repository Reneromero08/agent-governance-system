"""Show the measured example and the timing of recall versus fresh identification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B plot_recall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from io import BytesIO
import json
from statistics import median

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from slot import HERE, apply_rule, digest, seal

INK, GRAY, TEAL, ORANGE = "#142D42", "#516679", "#00796F", "#B44020"


def png(fig):
    out = BytesIO()
    fig.savefig(out, format="png", metadata={"Software": "CAT_CAS"})
    return out.getvalue()


def witness(data):
    case = next(s for s in data["streams"] if s["s"] == 1303)
    row = next(r for r in map(json.loads, (HERE / "records.jsonl").read_bytes().splitlines())
               if r["s"] == case["s"] and r["i"] == case["fork"]+case["first"])
    truth = row["faces"][0]
    candidates = case["event"]["left"]
    if candidates != [29, 42, 94] or not case["no_carry"]:
        raise ValueError("Different example")
    fig = Figure(figsize=(10, 4.85), dpi=150, facecolor="white")
    fig.text(.044, .897, "Five answers still fit three different rules", color=INK,
             size=20, weight="bold")
    fig.text(.045, .818, "Stream 1303    /    After observing 0, 1, 1, 0, 1, the Compass reused rule 42.",
             size=12, color=GRAY)
    for k, h in enumerate([*candidates, None]):
        word = apply_rule(h, row["public"]) if h is not None else truth
        errors = (word ^ truth).bit_count()
        head = "Hidden answer" if h is None else ("Rule 42  (stored)" if h == 42 else f"Rule {h}")
        label = "For scoring only" if h is None else f"{16-errors} of 16 correct"
        ax = fig.add_axes([.044+.237*k, .253, .20, .412])
        ax.set(xlim=(0, 4), ylim=(4, 0))
        ax.axis("off")
        ax.set_title(head, fontsize=12.5, color=TEAL if h == 42 else INK, weight="bold", pad=9)
        for j in range(16):
            x, y = j % 4, j//4
            bad = (word ^ truth) >> j & 1
            fill = "#FDE3D9" if bad else "#D8F2EC" if h == 42 else "#EDF1F5"
            color = ORANGE if bad else TEAL if h == 42 else INK
            ax.add_patch(Rectangle((x+.025, y+.025), .95, .95, color=fill, lw=0))
            ax.text(x+.50, y+.50, str(word >> j & 1), ha="center", va="center", color=color,
                    weight="bold", size=14)
        fig.text(.144+.237*k, .177, label, size=11, ha="center", color=GRAY if h is None else
                 ORANGE if errors else TEAL, weight="normal" if h is None else "bold")
    fig.text(.045, .052, "Forecasts on a new panel, read left to right by row. Orange cells mark mistakes.",
             color=GRAY, size=10.5)
    return png(fig)


def timing(data):
    fig = Figure(figsize=(10, 5.3), dpi=150, facecolor="white")
    fig.text(.08, .904, "How soon could the Compass use the rule again?", color=INK,
             size=18, weight="bold")
    fig.text(.081, .83, "Cumulative share of 64 streams reaching each milestone", size=12, color=GRAY)
    ax = fig.add_axes([.081, .227, .57, .51])
    ax.set(xlim=(-.2, 18.25), ylim=(-2, 102))
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(range(0, 19, 2))
    ax.set_xlabel("New answers since the rule returned", size=11, color=INK, labelpad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=GRAY, labelsize=10)
    ax.grid(axis="y", color="#DFE5EB")
    ax.set_axisbelow(True)
    for i, (key, name, color) in enumerate([("first", "Stored rule used", TEAL),
                                             ("unique", "Only one rule still fits", "#3E60AB"),
                                             ("posterior", "Live belief reaches 80%", ORANGE)]):
        times = [s[key] for s in data["streams"]]
        if None in times or max(times) > 18:
            raise ValueError("Timing range")
        x = range(max(times)+1)
        y = [100*sum(t <= v for t in times)/len(times) for v in x]
        ax.plot(x, y, color=color, lw=2.5, marker="o", ms=5.3, mec="white", mew=.7)
        fig.text(.686, .647-.161*i, name, weight="bold", color=color, size=11.5)
        fig.text(.686, .587-.161*i, f"Median of {median(times):g} answers", color=GRAY, size=10.5)
    fig.text(.083, .046, "Three streams were already using the stored rule at the change. They were excluded from strict recall.",
             size=9.7, color=GRAY)
    return png(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    save = parser.parse_args().write
    data = json.loads((HERE / "results.json").read_bytes())
    tape = json.loads((HERE / "tape.json").read_bytes())
    if data["tape"] != digest(HERE / "tape.json") or tape["records"] != digest(HERE / "records.jsonl"):
        raise ValueError("Journal drift")
    for name, render in (("example", witness), ("timing", timing)):
        seal(HERE / (name+".png"), render(data), save)
        print("Checked", name)
