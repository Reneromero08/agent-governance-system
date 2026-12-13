"""Plot the verified site by length tables and the minimum fixed measurements across two bands.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot_advice210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from band210 import check, options, require

OUTPUT = Path(__file__).with_name("ADVICE210.png")


def plot():
    data = check("ambiguity.json")
    require(check("advice.json")["bindings"]["cells"] == 56 and data["index"] == 26, "Proof drift")
    raw, wide = (data[k]["matrix"] for k in ("raw", "padded"))
    changed = [(j,k) for j in range(7) for k in range(4) if raw[j][k] != wide[j][k]]
    require(changed == [(3,3)] and data["lengths"] == [11,25,27,28], "Table drift")
    cover = check("cover.json")
    pairs = {band: sorted({j for r in cover["rows"] if r["band"] == band for j in r["selected"]})
             for band in (208,210)}
    require(pairs == {208:[5,6], 210:[4,5]} and len(cover["pairs"]) == 21, "Pair drift")
    ink, quiet, paper, focus = "#122D40", "#3D586B", "#FCFBF7", "#AE4917"
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":ink})
    fig = plt.figure(figsize=(10.2, 8.3), dpi=150, facecolor=paper)
    text = fig.text
    text(.05, .942, "One reading changes which lengths can be grouped", size=19, weight="bold")
    text(.05, .897, "State 26    /    210\u2013212    /    Each column is a finite product with the indicated number of prime factors.",
         color=quiet, size=10.7)
    labels = ["s = 3.5", "s = 4.5", "t = 1", "t = 5", "t = 20", "t = 50", "t = 100"]
    for x, table, name, obstruction in [
            (.05,raw,"Two numerical targets","25, 27 and 28 have no shared test."),
            (.525,wide,"Targets with \u00b110\u207b\u2077 padding","25 and 28 have no shared test.")]:
        text(x, .833, name, size=14, weight="bold")
        ax = fig.add_axes([x,.389,.424,.422])
        ax.set(xlim=(-1.08,4), ylim=(7,-.86))
        ax.axis("off")
        for k, length in enumerate(data["lengths"]):
            ax.text(k+.5,-.39,str(length),ha="center",va="center",weight="bold")
        for j, row in enumerate(table):
            ax.text(-.14,j+.5,labels[j],ha="right",va="center",color=focus if j==3 else quiet)
            for k, out in enumerate(row):
                active = (j,k) in changed
                ax.add_patch(Rectangle((k+.021,j+.037),.958,.926,facecolor="#11685F" if out else "#E2E9EB",
                                       edgecolor=focus if active else "none",linewidth=2.1))
                ax.text(k+.5,j+.5,"Out" if out else "Fits",size=10.5,ha="center",va="center",
                        weight="bold" if active else "normal",color=paper if out else ink)
        text(x, .352, obstruction, size=11.5, weight="bold")
    text(.05, .294, "Out means every allowed product misses the target. Fits means at least one assignment passes at this site.",
         size=10.6,color=quiet)
    text(.05, .257, "Only the outlined comparison changes. Complex sites use s = 2.5 + it. All ratios share the same baseline.",
         size=10.6,color=quiet)
    fig.add_artist(plt.Line2D([.05,.95],[.222,.222],color="#CBD7DB",lw=1,transform=fig.transFigure))
    text(.05,.163,"Smallest fixed sets across the usable states",weight="bold",size=13)
    for x, title, sites in [(.05,"208\u2013210   \u00b7   33 states",pairs[208]),
                            (.36,"210\u2013212   \u00b7   31 states",pairs[210]),
                            (.68,"Both bands   \u00b7   64 states",sorted(set(pairs[208]+pairs[210])))]:
        text(x,.107,title,color=quiet,size=10.7)
        text(x,.054,"t = "+", ".join(str(data["sites"][j][1]) for j in sites),size=14,weight="bold")
    out = BytesIO()
    fig.savefig(out, format="png", metadata={"Software":"Compass"})
    plt.close(fig)
    return out.getvalue()


if __name__ == "__main__":
    args = options(__doc__)
    contents = plot()
    if args.write:
        with OUTPUT.open("xb") as stream:
            stream.write(contents)
    require(OUTPUT.read_bytes() == contents, "Rendering changed")
