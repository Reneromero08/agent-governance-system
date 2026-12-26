"""Diagnostic plot of the frozen estimates and the rigorous outer envelope.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from fractions import Fraction
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

folder = Path(__file__).resolve().parent
rows = json.loads((folder/"results.json").read_text())["rows"]
design = json.loads((folder/"forecast.json").read_text())[1]
ex, ey = (float(Fraction(design[k])) for k in ("low_error", "high_error"))
navy, secondary, teal, coral = "#102746", "#49607a", "#007969", "#ba3b18"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": navy, "axes.labelcolor": secondary,
                     "xtick.color": secondary, "ytick.color": secondary})
fig = plt.figure(figsize=(12, 6), facecolor="white")
fig.text(.065, .933, "THE KNOWABILITY ENGINE     /     E3     /     PRIMON", color=teal,
         fontsize=10, weight="bold")
fig.text(.065, .852, "One gas reading, two ways to tell the waves apart",
         fontsize=22, weight="bold")
fig.text(.065, .793, "At a split 2, the original wave follows a parabola. A local change sends every mode to one point.",
         color=secondary, fontsize=12)
for i, box in enumerate(([.075,.222,.486,.47], [.665,.222,.296,.47])):
    ax = fig.add_axes(box)
    bound = (.16 if i else 2.15)
    x = np.linspace(-bound, bound, 1500)
    ax.fill_between(x, np.maximum(0, np.abs(x)-ex)**2-2-ey,
                    np.minimum(2, np.abs(x)+ex)**2-2+ey,
                    where=np.abs(x)<=2+ex, color=teal, alpha=.13, lw=0)
    ax.add_patch(Rectangle((-ex, 2-ey),2*ex,2*ey, color=coral,alpha=.18,lw=0))
    ax.plot(x[x**2<=4], x[x**2<=4]**2-2, color=teal, lw=1.4)
    for label, color in [("F",teal),("G",coral)]:
        points = [v["gas"] for v in rows if v["label"]==label]
        ax.scatter([v["x"] for v in points],[v["y"] for v in points],s=26,
                   color=color, edgecolor="white", lw=.5, zorder=4)
    ax.set_xlim(-bound, bound)
    ax.set_ylim(-4.15,4.15)
    ax.set_yticks([-4,-2,0,2,4])
    ax.set_xticks([-.125,0,.125] if i else [-2,-1,0,1,2])
    ax.set_xlabel("Estimate from the first coordinate", labelpad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#d4dfeb",lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    ax.set_title("Vanishing first harmonic" if i else "102 modes, each in two forms",
                 loc="left",weight="bold", fontsize=13, color=navy, pad=13)
    if not i:
        ax.set_ylabel("Fourth-mode estimate", labelpad=10)
        ax.text(.14,2.45,"Restricted", color=coral,weight="bold")
        ax.text(-.39,-3.17,"Original", color=teal,weight="bold")
    else:
        for j in [-.125,.125]:
            ax.axvline(j,ls="--",color=secondary,lw=.9)
        ax.plot([-.125,.125],[0,0],lw=1.4,color=navy)
        ax.annotate("+2.000",xy=(.00829,2),xytext=(.038,2.65),color=coral,weight="bold",arrowprops=dict(arrowstyle="-",color=coral))
        ax.annotate("-2.000",xy=(.00799,-2),xytext=(.038,-3.03),color=teal,weight="bold",arrowprops=dict(arrowstyle="-",color=teal))
        ax.text(-.114,.34,"D = -39, k = 1",color=navy)
fig.text(.065,.066,"Dots show noiseless estimates. Shading includes the infinite tail and absolute gas error up to 2$^{-26}$.",
         fontsize=11,color=secondary)
fig.text(.065,.025,"Right panel enlarges the center. Inside the dashed lines, the sign of the fourth mode decides.",fontsize=10,color=secondary)
fig.savefig(folder/"phase.png",dpi=135)
