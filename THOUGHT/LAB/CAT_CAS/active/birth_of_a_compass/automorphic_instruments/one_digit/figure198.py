"""Plot the two different spacing preferences on the fixed panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B figure198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO

from band198 import check, options, require
from digitbase import HERE


def render(summary):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, NullLocator
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    ink, gray, blue, red, green = "#152b42", "#4b6071", "#2259aa", "#b54431", "#00765e"
    fig = Figure(figsize=(11, 5.65), dpi=135)
    FigureCanvasAgg(fig)
    fig.text(.065, .916, "Where should the Compass measure?", color=ink, size=21, weight="bold")
    fig.text(.065, .85, "Median absolute error across 33 states  \u00b7  Eleven measured primes  \u00b7  Lower is better",
             color=gray, size=12)
    axes = [fig.add_axes((x, .225, .36, .47)) for x in (.10, .595)]
    ticks = list(range(5, 41, 5))
    labels = [f"{x/1000:.3f}"[1:] for x in ticks]

    def trace(axis, key, label, color, marker):
        y = [summary[str(x)][key]["median"] for x in ticks]
        axis.plot(ticks, y, color=color, marker=marker, lw=2.2, ms=6, label=label, clip_on=False)
        j = y.index(min(y))
        axis.scatter([ticks[j]], [y[j]], s=155, linewidths=1.5, edgecolors=color,
                     facecolor="none", zorder=4, clip_on=False)

    for axis, title, ylim, threshold, levels in zip(
            axes, ["Spectral parameter", "Hidden weight at 37"], [(5e-8, .025), (1.6e-5, .09)],
            [1e-4, .01], [range(-7, -1), range(-4, 0)], strict=True):
        axis.set_yscale("log")
        axis.set_ylim(*ylim)
        axis.set_xlim(4.5, 40.5)
        axis.set_xticks(ticks, labels)
        axis.yaxis.set_major_locator(FixedLocator([10.**j for j in levels]))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.grid(axis="y", color="#dce3e8", lw=.75)
        axis.set_axisbelow(True)
        axis.axhline(threshold, ls=(0, (4, 4)), color=gray, lw=1.25)
        for edge in axis.spines.values():
            edge.set_visible(False)
        axis.tick_params(length=0, pad=7, colors=gray, labelsize=10)
        axis.set_title(title, loc="left", size=14, weight="bold", color=ink, pad=28)
        axis.set_xlabel("Spacing in log height", color=gray, size=11, labelpad=9)
    trace(axes[0], "plain", "Ignore 37", red, "s")
    trace(axes[0], "r", "Fit 37 jointly", blue, "o")
    trace(axes[1], "w", "Fit 37 jointly", green, "D")
    for axis in axes:
        axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.014),
                    ncol=2, borderaxespad=0, borderpad=0, handlelength=1.6,
                    labelcolor=ink, fontsize=10)
    fig.text(.065, .041, "Circles mark the smallest median on each curve. Dashed lines mark the two test thresholds.",
             color=gray, size=10.5)
    out = BytesIO()
    fig.savefig(out, format="png", metadata={"Software": "Compass 198-200"})
    return out.getvalue()


if __name__ == "__main__":
    args = options(__doc__)
    png = render(check("site_scores.json")["summary"])
    file = HERE/"spacing198.png"
    if args.write:
        file.write_bytes(png)
    require(file.read_bytes() == png, "Figure differs")
